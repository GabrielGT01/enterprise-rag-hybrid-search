# RAG Fundamentals → Enterprise RAG System

A two-stage project exploring what makes Retrieval-Augmented Generation (RAG) work and
fail, then building up toward a more production-shaped system on top of those findings.

- **Part 1 (`rag_project.ipynb`)** — RAG Fundamentals: chunking strategies, retrieval
  comparison, naive RAG, failure analysis
- **Part 2 (`rag_project_2A.ipynb`)** — Enterprise RAG System: hybrid search (BM25 +
  dense), cross-encoder re-ranking, and an "I don't know" fallback for unanswerable
  questions

Both parts run against the same corpus so results are directly comparable across
stages.

## What This Project Does

**Part 1 — RAG Fundamentals**
https://github.com/GabrielGT01/rag-chunking-retrieval-strategies
1. Chunks a single document three ways — fixed-size, sentence-based, semantic — and
   compares how each one splits the text.
2. Builds a retriever per chunking strategy and scores retrieval quality on 10 test
   questions.
3. Implements a naive RAG pipeline (retrieve → stuff context → generate) and documents
   real failure cases using adversarial questions (vocabulary mismatch, multi-hop
   reasoning, unanswerable facts, ambiguous references).

**Part 2 — Enterprise RAG System**
1. Reuses the fixed-size chunking strategy from Part 1 (the most reliable of the three).
2. Adds a **sparse retriever (BM25)** alongside the existing dense retriever, and
   combines them with an `EnsembleRetriever` for hybrid search.
3. Adds a **cross-encoder re-ranker** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) that
   widens retrieval to top-7 candidates, then reranks down to the best top-3 before
   generation.
4. Adds an **"I don't know" fallback**: the prompt instructs the model to abstain when
   retrieved context doesn't contain the answer — confirmed working on a deliberately
   unanswerable test question.

## Repository Contents

| File | Description |
|---|---|
| `rag_project.ipynb` | Part 1: chunking comparison, naive RAG, failure analysis | https://github.com/GabrielGT01/rag-chunking-retrieval-strategies
| `rag_project_2A.ipynb` | Part 2: hybrid search, re-ranking, abstention fallback |
| `brasserie-knowledge-base.txt` | Source corpus — 11-section restaurant knowledge base (hours, menu, policies, FAQs) |
| `rag-project-report.pdf` | Write-up: retriever mechanics + top causes of naive RAG failure, with mitigations |
| `README.md` | This file |

## Methodology

**Corpus:** a single ~2,200-word document, deliberately varied (short FAQ answers,
multi-sentence policies, numeric details) so retrieval strategy has a visible effect.

**Chunking:** fixed-size (`RecursiveCharacterTextSplitter`, chunk_size=500, overlap=50)
— carried through both parts of the project.

**Part 2 retrieval stack:**
- *Dense* — Chroma vector store over the fixed-size chunks, OpenAI embeddings
- *Sparse* — `BM25Retriever` over the same chunks
- *Hybrid* — `EnsembleRetriever` combining dense + sparse
- *Re-ranker* — cross-encoder scores (question, chunk) pairs from a widened top-7
  candidate pool and keeps the best 3

**Test questions:** a 10-question set built specifically to stress different parts of
the pipeline — exact-term lookups (BM25-favorable), paraphrased/conceptual questions
(dense-favorable), a multi-hop question requiring two sections combined, a negation
question, a numeric-confusion question, a multi-source question, an ambiguous
question, and one deliberately unanswerable question to test abstention.

## Key Findings

- The cross-encoder re-ranker and the "I don't know" fallback both work as intended —
  the abstention case returned "I don't know" correctly on a question with no
  supporting information in the corpus.
- The hybrid-vs-dense-only comparison did not show a clear advantage for hybrid search
  on the current test set — both retrievers answered all 5 comparison questions
  correctly. Two likely causes: an `EnsembleRetriever` weighting typo
  (`weight=` instead of `weights=`) that may have caused it to fall back to equal
  weighting instead of the intended split, and a couple of test questions that mirror
  the source document's own phrasing closely enough that dense retrieval alone handles
  them fine.
- A `search_kwarg`/`search_kwargs` typo (carried over from Part 1) meant the dense
  retriever's `k=3` limit wasn't being applied in places — corrected as of this
  revision.
- PDF ingestion is not yet implemented — the corpus is still the single `.txt` file
  from Part 1, so source citation is chunk-level only (no page numbers yet).

## Setup & Usage

```bash
# Install dependencies
pip install langchain langchain-community langchain-classic langchain-openai \
            langchain-text-splitters chromadb rank_bm25 sentence-transformers \
            openai python-dotenv pandas

# Set your API key
echo "OPENAI_API_KEY=your-key-here" > .env

# Run Part 1 first (produces the chunking/retrieval baseline)
jupyter notebook rag_project.ipynb

# Then Part 2 (hybrid search, re-ranking, abstention)
jupyter notebook rag_project_2A.ipynb
```

## Known Issues / Next Steps

- [ ] Fix `EnsembleRetriever(..., weight=[0.6, 0.4])` → `weights=[0.6, 0.4]` and re-run
      the hybrid-vs-dense comparison
- [ ] Swap the `.txt` corpus for real PDFs to enable page-level citation
- [ ] Replace the prompt-only abstention with a numeric confidence check (rerank score
      or cosine similarity against a threshold) before generation, so abstention is
      measurable and tunable rather than relying on the LLM to self-report
- [ ] Add at least one test question with genuinely no lexical overlap with the source
      text, to properly stress-test hybrid vs. dense-only
- [ ] Add structured citation output (`{answer, sources: [{filename, page, excerpt}]}`)
