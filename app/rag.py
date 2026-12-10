import re, time
from .chunking import chunk_text, est_tokens
from .providers import (GeminiEmbedder, TfidfEmbedder, MemoryStore, PineconeStore,
                        QdrantStore, rerank, llm_answer, cosine, tokens)

NO_ANSWER = "I don't have enough information in the provided documents to answer that."

class RagService:
    def __init__(self, settings):
        self.s = settings
        self.embedder = (GeminiEmbedder(settings.gemini_api_key, settings.embedding_model, settings.embedding_dim)
                         if settings.gemini_api_key else TfidfEmbedder())
        dim = settings.embedding_dim if settings.gemini_api_key else TfidfEmbedder.dim
        if settings.vector_backend == "pinecone":
            self.store = PineconeStore(settings.pinecone_api_key, settings.pinecone_host)
        elif settings.vector_backend == "qdrant":
            self.store = QdrantStore(settings.qdrant_url, settings.qdrant_api_key,
                                     settings.qdrant_collection, dim)
        else:
            self.store = MemoryStore()

    def ingest(self, title, text):
        t0 = time.perf_counter()
        chunks = chunk_text(text, title, self.s.chunk_tokens, self.s.chunk_overlap_ratio)
        if not chunks:
            raise ValueError("No text to ingest")
        vectors = self.embedder.embed([c.text for c in chunks], task="RETRIEVAL_DOCUMENT")
        self.store.upsert(chunks, vectors)
        return {"doc_id": chunks[0].doc_id, "title": title, "chunks": len(chunks),
                "tokens": sum(c.token_count for c in chunks),
                "backend": self.s.vector_backend,
                "ms": round((time.perf_counter() - t0) * 1000)}

    def _mmr(self, query_vec, candidates, k):
        selected, pool = [], list(candidates)
        while pool and len(selected) < k:
            best, best_score = None, -1e9
            for cand in pool:
                rel = cand[0]
                div = max((cosine(cand[2], s[2]) for s in selected), default=0) if cand[2] else 0
                score = self.s.mmr_lambda * rel - (1 - self.s.mmr_lambda) * div
                if score > best_score:
                    best, best_score = cand, score
            selected.append(best); pool.remove(best)
        return selected

    def query(self, question, final_k=None):
        t0 = time.perf_counter()
        final_k = final_k or self.s.final_k
        qvec = self.embedder.embed([question], task="RETRIEVAL_QUERY")[0]
        candidates = self.store.query(qvec, self.s.retrieve_k)
        timings = {"retrieve_ms": round((time.perf_counter() - t0) * 1000)}
        if not candidates or max(c[0] for c in candidates) < self.s.min_score:
            return self._result(question, NO_ANSWER, [], t0, timings, 0, 0, no_answer=True)
        diversified = self._mmr(qvec, candidates, min(len(candidates), final_k * 2))
        t1 = time.perf_counter()
        ranked = rerank(self.s, question, diversified)[:final_k]
        timings["rerank_ms"] = round((time.perf_counter() - t1) * 1000)
        if not ranked or ranked[0][0] < self.s.min_score:
            return self._result(question, NO_ANSWER, [], t0, timings, 0, 0, no_answer=True)
        sources = [{"n": i + 1, "title": c.title, "chunk_id": c.chunk_id,
                    "chunk_index": c.chunk_index, "score": round(float(score), 4),
                    "snippet": c.text[:400]} for i, (score, c, _) in enumerate(ranked)]
        context = "\n\n".join(f"[{i+1}] ({c.title}) {c.text}" for i, (_, c, _) in enumerate(ranked))
        prompt = (
            "Answer the question using ONLY the numbered sources below. "
            "Cite every factual claim inline like [1] or [2], matching source numbers. "
            f"If the sources do not contain the answer, reply exactly: {NO_ANSWER}\n\n"
            f"Sources:\n{context}\n\nQuestion: {question}\nAnswer:")
        t2 = time.perf_counter()
        answer = llm_answer(self.s, prompt)
        if answer is None:  # extractive DEV FALLBACK
            answer = self._extractive(question, ranked)
        timings["llm_ms"] = round((time.perf_counter() - t2) * 1000)
        no_answer = NO_ANSWER.lower() in answer.lower()
        return self._result(question, answer, [] if no_answer else sources, t0, timings,
                            est_tokens(prompt), est_tokens(answer), no_answer=no_answer)

    def _extractive(self, question, ranked):
        q = set(tokens(question))
        scored = []
        for i, (_, chunk, _) in enumerate(ranked):
            for sent in re.split(r"(?<=[.!?])\s+", chunk.text):
                scored.append((len(q & set(tokens(sent))), sent.strip(), i + 1))
        scored.sort(key=lambda x: -x[0])
        picks, seen = [], set()
        for overlap, sent, n in scored:
            if overlap >= 1 and sent not in seen:
                picks.append(f"{sent} [{n}]"); seen.add(sent)
            if len(picks) >= 3:
                break
        return " ".join(picks) if picks else NO_ANSWER

    def _result(self, q, answer, sources, t0, timings, in_tok, out_tok, no_answer=False):
        cost = (in_tok * self.s.cost_input_per_m + out_tok * self.s.cost_output_per_m) / 1_000_000
        return {"question": q, "answer": answer, "sources": sources, "no_answer": no_answer,
                "timing_ms": {**timings, "total_ms": round((time.perf_counter() - t0) * 1000)},
                "tokens": {"input_est": in_tok, "output_est": out_tok},
                "cost_usd_est": round(cost, 6),
                "backends": self.s.public_status()}
