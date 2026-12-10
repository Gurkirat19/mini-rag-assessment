import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from app.chunking import chunk_text, est_tokens
from app.config import Settings
from app.rag import RagService, NO_ANSWER

DOC = ("The Eiffel Tower is located in Paris, France. It was completed in 1889 for the World's Fair. "
       "The tower is 330 metres tall including antennas. Gustave Eiffel's company designed and built it. "
       "Photosynthesis is how plants convert sunlight, water and carbon dioxide into oxygen and glucose. "
       "Chlorophyll in leaves absorbs sunlight for photosynthesis. ") * 3

def test_chunking_size_overlap_metadata():
    long_text = " ".join(f"Sentence number {i} discusses topic {i % 7} in some detail here." for i in range(400))
    chunks = chunk_text(long_text, "Long", chunk_tokens=1000, overlap_ratio=0.12)
    assert len(chunks) > 1
    assert all(c.token_count <= 1200 for c in chunks)
    assert all(c.title == "Long" and c.doc_id and c.chunk_id for c in chunks)
    # overlap: start of chunk 2 appears in chunk 1
    assert chunks[1].text.split(".")[0].strip()[:40] in chunks[0].text
    try:
        chunk_text(long_text, chunk_tokens=500); assert False
    except ValueError: pass

def test_ingest_query_citations_fallback():
    rag = RagService(Settings())  # no keys -> dev fallback
    out = rag.ingest("Facts", DOC)
    assert out["chunks"] >= 1
    res = rag.query("Where is the Eiffel Tower located and when was it completed?")
    assert not res["no_answer"]
    assert "Paris" in res["answer"]
    cited = [int(n) for n in re.findall(r"\[(\d+)\]", res["answer"])]
    assert cited, "answer must carry inline citations"
    assert all(1 <= n <= len(res["sources"]) for n in cited), "citation mapping must resolve to sources"
    assert res["sources"][0]["title"] == "Facts"
    assert res["timing_ms"]["total_ms"] >= 0 and "cost_usd_est" in res

def test_no_answer():
    rag = RagService(Settings())
    rag.ingest("Facts", DOC)
    res = rag.query("What is the stock price of quantum banana futures on Mars?")
    assert res["no_answer"] and NO_ANSWER in res["answer"] and res["sources"] == []

def test_empty_store_no_answer():
    rag = RagService(Settings())
    assert rag.query("Anything at all?")["no_answer"]

def test_api_ingest_query():
    from fastapi.testclient import TestClient
    from app.main import app
    c = TestClient(app)
    assert c.get("/api/health").json()["ok"]
    r = c.post("/api/ingest", json={"title": "Facts", "text": DOC}); assert r.status_code == 200
    r = c.post("/api/query", json={"question": "How tall is the Eiffel Tower?"})
    assert r.status_code == 200 and "330" in r.json()["answer"]
    assert c.get("/").status_code == 200
