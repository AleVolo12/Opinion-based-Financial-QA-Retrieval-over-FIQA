**Opinion-based Financial QA Retrieval over FIQA**

This repository contains the implementation of a course project on **opinion-oriented financial question answering retrieval**.  
I build and evaluate lexical baselines on the FIQA dataset and compare **classical RM3 pseudo-relevance feedback** with a **local LLM-based query expansion** strategy.

---

## 1. Project Overview

Given a natural language financial question (e.g. *“Do financial advisors get better deals on mortgages?”*), the system retrieves evidence documents (microblogs and longer posts) that express relevant **opinions** about entities, instruments, and decisions.

We study:

> **Does LLM-based query expansion improve retrieval effectiveness for opinion-based financial QA compared to standard lexical baselines and classical RM3 expansion?**

### Methods (high-level)

- **Phase I – Lexical baselines**
  - Index FIQA with **PyTerrier + Terrier**.
  - Evaluate **BM25**, **TF–IDF**, **PL2** on FIQA topics and qrels.

- **Phase II – Advanced runs**
  - **BM25 + RM3 + ENT_TYPE**  
    RM3 pseudo-relevance feedback + a light reranker that:
    - boosts documents matching query entities,
    - slightly prefers very short “microblog-like” texts.
  - **BM25 + LLM-QE + fusion + ENT_TYPE**  
    Local **LLaMA-based query expansion** (via Ollama) with:
    - prompt-constrained keywords,
    - score fusion with baseline BM25,
    - same ENT_TYPE reranker.

All experiments are orchestrated by a single Python script.

---

## 2. Repository Structure

```text
cash-finqa-ir/
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ src/
│  └─ finqa_retrieval.py      # main script: indexing + Phase I + Phase II
├─ report/
│  ├─ report.pdf              # final project report 
│  └─ initial_proposal.pdf
└─ misc/
   └─ prompts_examples.md     # prompt used for LLM QE + good/bad examples