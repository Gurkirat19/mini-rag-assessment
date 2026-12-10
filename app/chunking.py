import hashlib, re
from dataclasses import dataclass, asdict

def est_tokens(text: str) -> int:
    # ~1 token per 0.75 words for English; good enough for chunk sizing/estimates
    return max(1, round(len(text.split()) / 0.75))

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    chunk_index: int
    text: str
    char_start: int
    char_end: int
    token_count: int
    def to_dict(self): return asdict(self)

def chunk_text(text: str, title: str = "Untitled", chunk_tokens: int = 1000,
               overlap_ratio: float = 0.12) -> list[Chunk]:
    """Sentence-aware chunking: 800-1200 token target (default 1000), 10-15% overlap."""
    if not 800 <= chunk_tokens <= 1200:
        raise ValueError("chunk_tokens must be 800-1200")
    if not 0.10 <= overlap_ratio <= 0.15:
        raise ValueError("overlap_ratio must be 0.10-0.15")
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    if not text:
        return []
    doc_id = hashlib.sha256((title + "\0" + text).encode()).hexdigest()[:16]
    sentences = re.split(r"(?<=[.!?])\s+|\n\n+", text)
    sentences = [s.strip() for s in sentences if s.strip()]
    # split over-long sentences by words
    units = []
    for s in sentences:
        if est_tokens(s) <= chunk_tokens:
            units.append(s)
        else:
            words = s.split()
            step = int(chunk_tokens * 0.75)
            for i in range(0, len(words), step):
                units.append(" ".join(words[i:i + step]))
    chunks, cur, cur_tokens = [], [], 0
    overlap_tokens = int(chunk_tokens * overlap_ratio)
    pos = 0
    def emit(cur_units):
        nonlocal pos
        body = " ".join(cur_units)
        start = text.find(cur_units[0][:60], pos)
        if start < 0: start = pos
        end = start + len(body)
        pos = max(pos, start + 1)
        idx = len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{doc_id}-{idx}", doc_id=doc_id, title=title, chunk_index=idx,
            text=body, char_start=start, char_end=end, token_count=est_tokens(body)))
    for u in units:
        t = est_tokens(u)
        if cur and cur_tokens + t > chunk_tokens:
            emit(cur)
            # carry tail units totalling ~overlap_tokens into next chunk
            tail, tt = [], 0
            for prev in reversed(cur):
                pt = est_tokens(prev)
                if tt + pt > overlap_tokens and tail:
                    break
                tail.insert(0, prev); tt += pt
            cur, cur_tokens = tail, tt
        cur.append(u); cur_tokens += t
    if cur:
        emit(cur)
    return chunks
