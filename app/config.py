import os
from dataclasses import dataclass

@dataclass
class Settings:
    gemini_api_key: str = ""
    groq_api_key: str = ""
    pinecone_api_key: str = ""
    pinecone_index: str = "mini-rag"
    pinecone_host: str = ""
    qdrant_url: str = ""
    qdrant_api_key: str = ""
    qdrant_collection: str = "mini_rag"
    cohere_api_key: str = ""
    jina_api_key: str = ""
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    llm_model_gemini: str = "gemini-flash-lite-latest"
    llm_model_groq: str = "llama-3.3-70b-versatile"
    chunk_tokens: int = 1000
    chunk_overlap_ratio: float = 0.12
    retrieve_k: int = 20
    final_k: int = 5
    mmr_lambda: float = 0.7
    min_score: float = 0.08
    # USD per 1M tokens, estimates only; override for your provider/plan
    cost_input_per_m: float = 0.10
    cost_output_per_m: float = 0.40

    @classmethod
    def from_env(cls):
        s = cls()
        for f in s.__dataclass_fields__:
            v = os.getenv(f.upper())
            if v is not None and v != "":
                cur = getattr(s, f)
                setattr(s, f, type(cur)(v) if not isinstance(cur, str) else v)
        return s

    @property
    def vector_backend(self):
        if self.pinecone_api_key and self.pinecone_host:
            return "pinecone"
        if self.qdrant_url:
            return "qdrant"
        return "memory-dev-fallback"

    @property
    def embedding_backend(self):
        return "gemini" if self.gemini_api_key else "tfidf-dev-fallback"

    @property
    def llm_backend(self):
        if self.gemini_api_key:
            return "gemini"
        if self.groq_api_key:
            return "groq"
        return "extractive-dev-fallback"

    @property
    def reranker_backend(self):
        if self.cohere_api_key:
            return "cohere"
        if self.jina_api_key:
            return "jina"
        return "lexical-dev-fallback"

    def public_status(self):
        return {
            "vector_backend": self.vector_backend,
            "embedding_backend": self.embedding_backend,
            "llm_backend": self.llm_backend,
            "reranker_backend": self.reranker_backend,
            "production_ready": self.vector_backend != "memory-dev-fallback"
            and self.embedding_backend == "gemini"
            and self.llm_backend != "extractive-dev-fallback"
            and self.reranker_backend != "lexical-dev-fallback",
            "chunk_tokens": self.chunk_tokens,
            "chunk_overlap_ratio": self.chunk_overlap_ratio,
            "retrieve_k": self.retrieve_k,
            "final_k": self.final_k,
        }
