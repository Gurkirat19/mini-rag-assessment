# Mini RAG — Predusk Assessment

Grounded question-answering over your own documents: paste/upload text, ask questions,
get answers with inline citations `[1] [2]` and sources listed below, plus timing and
token/cost estimates. Python FastAPI backend + static frontend served by FastAPI
(single deployable). All API keys stay server-side (env vars only).

## Architecture

```
Browser (static HTML/JS, served by FastAPI)
   │  POST /api/ingest {title, text}        POST /api/query {question}
   ▼
FastAPI app (app/main.py)
   ├─ Chunking (app/chunking.py)  sentence-aware, 1000 tokens, 12% overlap, metadata
   ├─ Embeddings ── Gemini gemini-embedding-001 (768-dim)   [dev fallback: hashed TF]
   ├─ Vector DB ─── Pinecone OR Qdrant Cloud (hosted)     [dev fallback: in-memory]
   ├─ Retriever ─── top-20 vector search → MMR (λ=0.7) diversification
   ├─ Reranker ──── Cohere rerank-v3.5 OR Jina reranker  [dev fallback: lexical]
   └─ LLM ───────── Gemini 2.0 Flash OR Groq Llama-3.3-70B, grounded prompt,
                    inline citations, explicit no-answer reply [dev fallback: extractive]
```

## Design choices

- **Chunking:** sentence-aware packing to a 1000-token target (configurable 800–1200),
  12% overlap (configurable 10–15%) carried from the tail of the previous chunk so
  answers spanning boundaries aren't lost. Metadata per chunk: `doc_id`, `chunk_id`,
  `title`, `chunk_index`, char offsets, token count.
- **Index config:** cosine similarity; dimension = embedding dimension (768 for
  `gemini-embedding-001`). Pinecone: create index `mini-rag`, dimension 768, metric
  cosine, then set `PINECONE_HOST`. Qdrant: collection `mini_rag` is auto-created
  (`size=768, distance=Cosine`). If you change embedding model/dimension, recreate
  the index/collection and re-ingest.
- **Retriever:** embed query (`RETRIEVAL_QUERY` task type), fetch top-20, MMR
  (λ=0.7) to drop near-duplicate chunks, then cross-encoder rerank (Cohere/Jina)
  down to final top-5.
- **Grounding:** prompt restricts the LLM to numbered sources, requires inline
  `[n]` citations for factual claims, and mandates an exact no-answer sentence when
  sources don't contain the answer. A minimum retrieval score also short-circuits
  to no-answer before calling the LLM (saves cost, avoids hallucination).
- **Providers (env-selected):** embeddings+LLM Gemini, or LLM Groq (embeddings still
  Gemini); vector DB Pinecone or Qdrant; reranker Cohere or Jina. With no keys the
  app runs a clearly-labelled **dev fallback** (in-memory TF vectors, lexical rerank,
  extractive answers) so it can be demoed/tested keyless — production requires the
  hosted services above, and `/api/health` reports which backends are active.
- **Cost estimate:** token counts are estimated (~words/0.75) and priced with
  configurable per-1M-token rates (`COST_INPUT_PER_M`, `COST_OUTPUT_PER_M`).

## Quick start

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in keys; export them or use your host's env settings
uvicorn app.main:app --reload --port 8000
# open http://localhost:8000 — ingest a document, then ask questions
pytest tests/ -q       # needs: pip install pytest httpx
```

## Deploy (free tiers)

- **Render:** push repo, New → Blueprint (uses `render.yaml`), set env vars in dashboard.
- **Hugging Face Spaces:** Docker SDK space using the included `Dockerfile` (port 7860),
  set secrets in Space settings.
- **Vercel:** possible via a serverless wrapper, but Render/HF suit this long-running
  FastAPI app better; frontend is static and served by the same service either way.
- Free accounts/keys needed: Gemini (AI Studio), Pinecone *or* Qdrant Cloud,
  Cohere *or* Jina. No keys in the repo — `.env` is gitignored.

## Evaluation

`eval/gold_qa.json` holds 5 gold Q/A pairs (+1 no-answer probe) over the test corpus.
Precision@k = relevant chunks in top-k ÷ k; Recall@k = relevant retrieved ÷ total
relevant. With one relevant chunk per question, Recall@5 = 1.0 iff it's retrieved;
report Precision@1/MRR alongside Precision@5 (capped at 0.2 here) for a fairer read.

## Remarks

- Built as a single deployable to keep free-tier hosting simple; splitting frontend
  (Vercel) and backend (Render) is a drop-in change since the UI only calls `/api/*`.
- Token counting is approximate; swap in the provider's tokenizer for exact billing.
- Ingest is synchronous — fine for assessment scale; a queue + batch embedding would
  be the next step for large corpora. Re-ingesting the same title+text is idempotent
  (deterministic `doc_id`/`chunk_id`).
- Uploads are read as text in the browser (.txt/.md); PDF parsing (e.g. PyMuPDF)
  would be added server-side for production document types.
