#!/usr/bin/env python3
"""
Script version of the final Colab notebook.
- Index FIQA with PyTerrier
- Phase I: BM25, TF–IDF, PL2 baselines
- Phase II: BM25+RM3+ENT_TYPE and BM25+LLM-QE+fusion+ENT_TYPE
"""

import os
import shutil
import re
import requests
import pandas as pd
import pyterrier as pt
from pyterrier.measures import MAP, nDCG, P, R

# ---------- Global state for reranker ----------

qid2query = {}  # filled in main() after loading FIQA topics


# ---------- PyTerrier / dataset setup ----------


def setup_pyterrier():
    """Initialize PyTerrier (only once)."""
    if not pt.started():
        pt.init()


def load_dataset():
    """
    Load the FIQA BEIR test split via PyTerrier/ir_datasets.

    Returns:
        dataset: PyTerrier dataset handle
        queries: DataFrame with ['qid', 'query']
        qrels:   DataFrame with qrels
    """
    dataset = pt.get_dataset("irds:beir/fiqa/test")
    queries = dataset.get_topics()
    # Remove ':' because Terrier interprets them as field separators
    queries["query"] = queries["query"].str.replace(":", " ", regex=False)
    qrels = dataset.get_qrels()
    return dataset, queries, qrels


def build_index(dataset, index_path="./fiqa_index"):
    """
    Build a Terrier index over the FIQA 'text' field.

    Args:
        dataset: FIQA dataset
        index_path: directory where Terrier index is stored

    Returns:
        index_ref: Terrier index reference for PyTerrier
    """
    if os.path.exists(index_path):
        shutil.rmtree(index_path)

    indexer = pt.IterDictIndexer(
        index_path,
        meta=["docno"],
        text_attrs=["text"],
        properties={
            "terrier.index.built.fields": "true"
        },  # enable field-based indexing
    )
    index_ref = indexer.index(dataset.get_corpus_iter())
    return index_ref


# ---------- Entity + document-type aware reranker ----------


def extract_simple_entities(query: str):
    """
    Very simple entity extractor:
    - keep tokens that are all-caps with length >= 2
    - or contain digits (tickers, codes, etc.)
    """
    tokens = re.findall(r"[A-Za-z0-9$\.]+", query)  # keep alphanumeric + $ .
    ents = []
    for t in tokens:
        if (t.isupper() and len(t) >= 2) or any(c.isdigit() for c in t):
            ents.append(t.upper())
    return list(set(ents))  # unique entities


def ent_type_rerank(df, alpha=0.2, beta=0.2, short_threshold=200):
    """
    Second-stage reranker that uses:
    - entity matches (from the original query)
    - document length as a proxy for document type (short = microblog-like)

    Args:
        df: results for a single query (output of previous stage)
        alpha: weight for entity matches
        beta:  weight for short-document bonus
        short_threshold: length threshold for "short" docs

    Returns:
        DataFrame with adjusted 'score', sorted descending.
    """
    # Access the original query via the global qid2query mapping
    qid = str(df["qid"].iloc[0])
    qtext = qid2query.get(qid, "")
    entities = extract_simple_entities(qtext)

    df = df.copy()

    # length-based type (short vs long)
    lengths = df["text"].str.len()
    is_short = (lengths < short_threshold).astype(int)

    # entity matches: count how many query entities appear in the document text
    if entities:
        text_upper = df["text"].str.upper()
        ent_matches = text_upper.apply(lambda t: sum(ent in t for ent in entities))
    else:
        ent_matches = 0

    # adjust score with entity (alpha) and type (beta) bonuses
    df["score"] = df["score"] + alpha * ent_matches + beta * is_short

    # return results sorted by the new score
    return df.sort_values("score", ascending=False)


# ---------- LLM-based query expansion (local LLaMA via Ollama) ----------


def build_prompt(query: str) -> str:
    """
    Build the prompt for the local LLaMA model.
    It encodes "bad vs good" examples and strict rules on what to output.
    """
    return f"""You expand financial search queries for a BM25 search engine.

        Goal:
        Given the user's question, add a SMALL number of extra keywords that are specific and helpful for retrieval, not generic. Focus on:
        - entities (company names, credit unions, banks, lawyers, etc.)
        - concrete financial/legal concepts (e.g. loan underwriting, account seasoning, conflict of interest, probate, estate planning)
        - sentiment or intent words (e.g. fraud, loophole, obligation, requirement)

        Bad vs good examples from similar questions:

        Example 1
        User question:
        "Do financial advisors get better deals on mortgages?"

        Bad expansion (too generic, not focused):
        "company names tickers indices ETFs currencies credit spread default risk earnings surprise sector industry"

        Good expansion (more specific and focused):
        "mortgage brokers preferential rates commission conflict of interest loan discounts advisor incentives"

        Example 2
        User question:
        "Am I 'cheating the system' by opening up a tiny account with a credit union and then immediately applying for a huge loan?"

        Bad expansion (just repeats and is vague):
        "Am I cheating the system by opening up a tiny account with a credit union and then immediately applying for a huge loan credit union chequing account loan to value ratio credit score"

        Good expansion:
        "credit union underwriting loan eligibility account seasoning fraud risk relationship banking"

        Example 3
        User question:
        "Am I required to have a lawyer create / oversee creation of my will?"

        Bad expansion (repeats and adds generic legal words):
        "Am I required to have a lawyer create oversee creation of my will estate planning wills lawyers probate law estate attorney inheritance tax"

        Good expansion:
        "self drafted will validity diy will probate requirements witness requirements estate planning attorney legal enforceability"

        Rules you MUST follow:
        - Do NOT repeat any word or phrase that already appears in the user's question.
        - Do NOT repeat the original question text.
        - Do NOT output full sentences or explanations.
        - Do NOT use ':' characters.
        - Avoid very generic financial words like: market, markets, stock, stocks, price, prices, trading, finance, financial, economy, economic, investor, investors, company, companies, sector, industry, indices, index, tickers, ticker, etfs, etf, currencies, currency, UNLESS the user explicitly mentions them and they are central to the question.
        - Output ONLY 3–8 short keywords or short phrases.
        - Output everything on ONE LINE, keywords separated by spaces.
        - If you are unsure, prefer fewer, more specific keywords over many generic ones.

        Now expand this new user question:

        \"\"\"{query}\"\"\"

        Expanded keywords:"""


def clean_for_terrier(text: str) -> str:
    """Remove problematic characters for Terrier and normalize whitespace."""
    text = text.replace(":", " ")
    text = re.sub(
        r"[^a-zA-Z0-9$%.\-\s]", " ", text
    )  # keep letters, digits, $, %, ., -, space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def llama_expand_query(original_query: str, model_name: str = "llama3.2:3b") -> str:
    """
    Call the local Ollama server to get an expansion for a single query.

    Args:
        original_query: raw query text
        model_name: Ollama model name, e.g. "llama3.2:3b"

    Returns:
        expanded query: original + extra keywords (cleaned for Terrier)
    """
    prompt = build_prompt(original_query)

    resp = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": 16,
                "temperature": 0.0,
            },
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    expansion = data.get("response", "")

    original_query_clean = clean_for_terrier(original_query)
    expansion_clean = clean_for_terrier(expansion)

    if expansion_clean:
        return original_query_clean + " " + expansion_clean
    else:
        return original_query_clean


def precompute_llm_expansions(queries: pd.DataFrame, model_name: str = "llama3.2:3b"):
    """
    Pre-compute LLM-expanded queries for all FIQA queries.

    Args:
        queries: DataFrame with columns ['qid', 'query']
        model_name: name of the Ollama model to use

    Returns:
        dict: {qid -> expanded_query}
    """
    expanded = {}
    total = len(queries)
    print(f"Precomputing LLM-based expansions for {total} queries...")
    for i, row in enumerate(queries.itertuples(index=False), start=1):
        qid = row.qid
        original_query = row.query
        expanded[qid] = llama_expand_query(original_query, model_name=model_name)
        if i % 40 == 0 or i == total:
            print(f"Expanded {i}/{total} queries ({i / total:.1%})")
    return expanded


# ---------- Model building & evaluation ----------


def build_phase1_models(index_ref):
    """
    Build Phase I classical lexical models over the given index.

    Returns:
        bm25, tfidf, pl2
    """
    # Note: BatchRetrieve is deprecated in favor of pt.terrier.Retriever,
    # but we keep it here for consistency with the course material.
    bm25 = pt.BatchRetrieve(index_ref, wmodel="BM25")
    tfidf = pt.BatchRetrieve(index_ref, wmodel="TF_IDF")
    pl2 = pt.BatchRetrieve(index_ref, wmodel="PL2")
    return bm25, tfidf, pl2


def build_phase2_pipelines(index_ref, dataset, bm25, expanded_queries_map):
    """
    Build Phase II pipelines:
    - BM25 + RM3 + ENT_TYPE
    - BM25 + LLM-QE + fusion + ENT_TYPE

    Returns:
        bm25_rm3_ent_type, bm25_llm_ent_type
    """
    # helper to attach the 'text' field to results
    get_text = pt.text.get_text(dataset, "text")

    # Wrap the reranker as a by-query transformer
    ent_type_reranker = pt.apply.by_query(ent_type_rerank)

    # --- Run B: BM25 + RM3 + ENT_TYPE ---
    rm3 = pt.rewrite.RM3(index_ref)
    bm25_rm3 = bm25 >> rm3 >> bm25
    bm25_rm3_100 = bm25_rm3 % 100  # keep only top 100
    bm25_rm3_ent_type = bm25_rm3_100 >> get_text >> ent_type_reranker

    # --- Run C: BM25 + LLM-QE + fusion + ENT_TYPE ---

    def use_precomputed_llm_queries(row):
        # inject the expanded query into the pipeline using the qid
        return expanded_queries_map[row["qid"]]

    llm_qe = pt.apply.query(use_precomputed_llm_queries)
    bm25_qe = llm_qe >> bm25

    # Fuse original BM25 and BM25 on LLM-expanded queries
    bm25_llm_fused = 2 * bm25 + 1 * bm25_qe
    bm25_llm_fused_100 = bm25_llm_fused % 100
    bm25_llm_ent_type = bm25_llm_fused_100 >> get_text >> ent_type_reranker

    return bm25_rm3_ent_type, bm25_llm_ent_type


def evaluate_systems(
    bm25, tfidf, pl2, bm25_rm3_ent_type, bm25_llm_ent_type, queries, qrels
):
    """
    Run PyTerrier Experiment over Phase I and Phase II systems and print results.
    """
    metrics = [
        MAP,
        nDCG @ 5,
        nDCG @ 10,
        P @ 1,
        P @ 5,
        P @ 10,
        R @ 5,
        R @ 10,
    ]

    results = pt.Experiment(
        [bm25, tfidf, pl2, bm25_rm3_ent_type, bm25_llm_ent_type],
        queries,
        qrels,
        eval_metrics=metrics,
        names=[
            "Phase I: BM25",
            "Phase I: TFIDF",
            "Phase I: PL2",
            "Phase II: BM25+RM3+ENT_TYPE",
            "Phase II: BM25+LLM+ENT_TYPE",
        ],
    )

    print("\n=== Global results ===")
    print(results.to_string(index=False))

    # Compute relative improvements over BM25 (for a few main metrics)
    bm25_row = results[results["name"] == "Phase I: BM25"].iloc[0]
    improvements = results.set_index("name").copy()
    for col in ["AP", "P@1", "P@5", "P@10", "R@5", "R@10"]:
        improvements[col] = (improvements[col] - bm25_row[col]) / bm25_row[col] * 100.0
    improvements = improvements.round(2)

    print("\n=== Improvement over BM25 (%, selected metrics) ===")
    print(improvements[["AP", "P@1", "P@5", "P@10", "R@5", "R@10"]].to_string())


# ---------- main entry point ----------


def main():
    setup_pyterrier()

    # 1) Load dataset, topics, qrels
    dataset, queries, qrels = load_dataset()

    # 2) Build global qid -> query mapping for the reranker
    global qid2query
    qid2query = dict(zip(queries["qid"].astype(str), queries["query"]))

    # 3) Build index
    index_ref = build_index(dataset)

    # 4) Phase I models
    bm25, tfidf, pl2 = build_phase1_models(index_ref)

    # 5) Precompute LLM-based query expansions (requires Ollama running)
    expanded_queries_map = precompute_llm_expansions(queries, model_name="llama3.2:3b")

    # 6) Phase II pipelines (RM3 vs LLM-QE, both with ENT_TYPE reranker)
    bm25_rm3_ent_type, bm25_llm_ent_type = build_phase2_pipelines(
        index_ref, dataset, bm25, expanded_queries_map
    )

    # 7) Evaluate all systems
    evaluate_systems(
        bm25, tfidf, pl2, bm25_rm3_ent_type, bm25_llm_ent_type, queries, qrels
    )


if __name__ == "__main__":
    main()
