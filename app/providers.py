"""Provider clients: embeddings, hosted vector DBs, rerankers, LLMs.
Production path uses hosted services; clearly-labelled dev fallbacks run keyless."""
import hashlib, math, re
from collections import Counter
import httpx

STOP = set("the a an and or of to in is are was were for on with as by at from that this it be".split())
def tokens(text): return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 2]

# ---------- embeddings ----------
class GeminiEmbedder:
    def __init__(self, key, model, dim): self.key, self.model, self.dim = key, model, dim
    def embed(self, texts, task="RETRIEVAL_DOCUMENT"):
        out = []
        with httpx.Client(timeout=60) as c:
            for t in texts:
                r = c.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:embedContent",
                    headers={"x-goog-api-key": self.key},
                    json={"content": {"parts": [{"text": t}]}, "taskType": task,
                          "outputDimensionality": self.dim})
                r.raise_for_status()
                out.append(r.json()["embedding"]["values"])
        return out

class TfidfEmbedder:
    """DEV FALLBACK ONLY: hashed TF vectors, no external service."""
    dim = 512
    def embed(self, texts, task=None):
        vecs = []
        for t in texts:
            v = [0.0] * self.dim
            for w, n in Counter(tokens(t)).items():
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                v[h % self.dim] += 1 + math.log(n)
            norm = math.sqrt(sum(x * x for x in v)) or 1
            vecs.append([x / norm for x in v])
        return vecs

def cosine(a, b):
    return sum(x * y for x, y in zip(a, b)) / ((math.sqrt(sum(x*x for x in a)) or 1) * (math.sqrt(sum(y*y for y in b)) or 1))

# ---------- vector stores ----------
class MemoryStore:
    """DEV FALLBACK ONLY: in-process, lost on restart. Not for production."""
    def __init__(self): self.rows = []
    def upsert(self, chunks, vectors):
        ids = {c.chunk_id for c in chunks}
        self.rows = [r for r in self.rows if r[0].chunk_id not in ids]
        self.rows += list(zip(chunks, vectors))
    def query(self, vector, k):
        scored = sorted(((cosine(vector, v), c, v) for c, v in self.rows), key=lambda x: -x[0])
        return scored[:k]
    def count(self): return len(self.rows)

class PineconeStore:
    """Hosted Pinecone via REST. Index must pre-exist: dimension=EMBEDDING_DIM (768 default), metric=cosine."""
    def __init__(self, key, host): self.key, self.host = key, host.rstrip("/")
    def _h(self): return {"Api-Key": self.key, "Content-Type": "application/json"}
    def upsert(self, chunks, vectors):
        with httpx.Client(timeout=60) as c:
            for i in range(0, len(chunks), 100):
                batch = [{"id": ch.chunk_id, "values": v,
                          "metadata": {"title": ch.title, "doc_id": ch.doc_id,
                                       "chunk_index": ch.chunk_index, "text": ch.text[:40000]}}
                         for ch, v in zip(chunks[i:i+100], vectors[i:i+100])]
                r = c.post(f"{self.host}/vectors/upsert", headers=self._h(), json={"vectors": batch})
                r.raise_for_status()
    def query(self, vector, k):
        with httpx.Client(timeout=60) as c:
            r = c.post(f"{self.host}/query", headers=self._h(),
                       json={"vector": vector, "topK": k, "includeMetadata": True, "includeValues": True})
            r.raise_for_status()
        return [(m["score"], _chunk_from_meta(m["id"], m.get("metadata", {})), m.get("values", []))
                for m in r.json().get("matches", [])]
    def count(self): return -1  # unknown without stats call

class QdrantStore:
    """Hosted Qdrant (Qdrant Cloud free tier) via REST. Collection auto-created: size=dim, distance=Cosine."""
    def __init__(self, url, key, collection, dim):
        self.url, self.key, self.collection, self.dim = url.rstrip("/"), key, collection, dim
        self._ensured = False
    def _h(self):
        h = {"Content-Type": "application/json"}
        if self.key: h["api-key"] = self.key
        return h
    def _ensure(self, c):
        if self._ensured: return
        r = c.put(f"{self.url}/collections/{self.collection}", headers=self._h(),
                  json={"vectors": {"size": self.dim, "distance": "Cosine"}})
        if r.status_code not in (200, 201, 409): r.raise_for_status()
        self._ensured = True
    def upsert(self, chunks, vectors):
        with httpx.Client(timeout=60) as c:
            self._ensure(c)
            pts = [{"id": int(hashlib.sha256(ch.chunk_id.encode()).hexdigest()[:15], 16),
                    "vector": v,
                    "payload": {"chunk_id": ch.chunk_id, "title": ch.title, "doc_id": ch.doc_id,
                                "chunk_index": ch.chunk_index, "text": ch.text}}
                   for ch, v in zip(chunks, vectors)]
            r = c.put(f"{self.url}/collections/{self.collection}/points?wait=true",
                      headers=self._h(), json={"points": pts})
            r.raise_for_status()
    def query(self, vector, k):
        with httpx.Client(timeout=60) as c:
            self._ensure(c)
            r = c.post(f"{self.url}/collections/{self.collection}/points/search", headers=self._h(),
                       json={"vector": vector, "limit": k, "with_payload": True, "with_vector": True})
            r.raise_for_status()
        return [(p["score"], _chunk_from_meta(p["payload"].get("chunk_id", str(p["id"])), p["payload"]),
                 p.get("vector", [])) for p in r.json().get("result", [])]
    def count(self): return -1

def _chunk_from_meta(chunk_id, meta):
    from .chunking import Chunk, est_tokens
    text = meta.get("text", "")
    return Chunk(chunk_id=chunk_id, doc_id=meta.get("doc_id", ""), title=meta.get("title", "Untitled"),
                 chunk_index=int(meta.get("chunk_index", 0)), text=text,
                 char_start=0, char_end=len(text), token_count=est_tokens(text) if text else 0)

# ---------- rerankers ----------
def rerank(settings, query, candidates):
    """candidates: list[(score, chunk, vector)] -> reordered list with rerank score."""
    docs = [c.text for _, c, _ in candidates]
    if settings.cohere_api_key:
        with httpx.Client(timeout=60) as cl:
            r = cl.post("https://api.cohere.com/v2/rerank",
                        headers={"Authorization": f"Bearer {settings.cohere_api_key}"},
                        json={"model": "rerank-v3.5", "query": query, "documents": docs,
                              "top_n": len(docs)})
            r.raise_for_status()
        return [(x["relevance_score"], candidates[x["index"]][1], candidates[x["index"]][2])
                for x in r.json()["results"]]
    if settings.jina_api_key:
        with httpx.Client(timeout=60) as cl:
            r = cl.post("https://api.jina.ai/v1/rerank",
                        headers={"Authorization": f"Bearer {settings.jina_api_key}"},
                        json={"model": "jina-reranker-v2-base-multilingual", "query": query,
                              "documents": docs, "top_n": len(docs)})
            r.raise_for_status()
        return [(x["relevance_score"], candidates[x["index"]][1], candidates[x["index"]][2])
                for x in r.json()["results"]]
    # DEV FALLBACK: lexical overlap blended with vector score
    q = set(tokens(query))
    out = []
    for score, chunk, vec in candidates:
        overlap = len(q & set(tokens(chunk.text))) / max(1, len(q))
        out.append((0.5 * score + 0.5 * overlap, chunk, vec))
    return sorted(out, key=lambda x: -x[0])

# ---------- LLMs ----------
def llm_answer(settings, prompt):
    if settings.gemini_api_key:
        with httpx.Client(timeout=90) as c:
            r = c.post(f"https://generativelanguage.googleapis.com/v1beta/models/{settings.llm_model_gemini}:generateContent",
                       headers={"x-goog-api-key": settings.gemini_api_key},
                       json={"contents": [{"parts": [{"text": prompt}]}],
                             "generationConfig": {"temperature": 0.1}})
            r.raise_for_status()
        return r.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
    if settings.groq_api_key:
        with httpx.Client(timeout=90) as c:
            r = c.post("https://api.groq.com/openai/v1/chat/completions",
                       headers={"Authorization": f"Bearer {settings.groq_api_key}"},
                       json={"model": settings.llm_model_groq, "temperature": 0.1,
                             "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()
    return None  # caller uses extractive dev fallback
