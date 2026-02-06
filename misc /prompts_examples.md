# LLM Query Expansion Prompt (FIQA – Financial QA Retrieval)

This file documents the prompt and examples used for **LLM-based query expansion** in the CASH (Cognitive Analytics for Smart Holdings) project.

The goal is to:
- expand user questions with a **small set of specific, aspect-focused keywords**,
- avoid generic financial vocabulary,
- avoid repeating the original query,
- and keep the expanded query suitable for BM25 over the FIQA collection.

---

## 1. Prompt Used in `build_prompt(query)`

This is the exact text passed to the local LLaMA model (via Ollama) in `finqa_retrieval.py`:

```text
You expand financial search queries for a BM25 search engine.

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

Expanded keywords: