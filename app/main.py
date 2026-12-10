import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from .config import Settings
from .rag import RagService

settings = Settings.from_env()
rag = RagService(settings)
app = FastAPI(title="Predusk Mini RAG")
STATIC = Path(__file__).parent / "static"

class IngestIn(BaseModel):
    title: str = Field(default="Untitled", max_length=200)
    text: str = Field(min_length=1, max_length=500_000)

class QueryIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    final_k: int = Field(default=5, ge=1, le=10)

@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")

@app.get("/api/health")
def health():
    return {"ok": True, **settings.public_status(), "chunks_in_store": rag.store.count()}

@app.post("/api/ingest")
def ingest(body: IngestIn):
    try:
        return rag.ingest(body.title, body.text)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        raise HTTPException(502, f"Ingest failed: {e}")

@app.post("/api/query")
def query(body: QueryIn):
    try:
        return rag.query(body.question, body.final_k)
    except Exception as e:
        raise HTTPException(502, f"Query failed: {e}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
