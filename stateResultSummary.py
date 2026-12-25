from functools import lru_cache
from pathlib import Path
from config import DOCS_DIR, MAX_LEN_CHUNK
from chunking import chunking
from embeddings import embeddings
from my_types import ResultSummary

@lru_cache(maxsize=1)
def stateResultSummary() -> ResultSummary:
    """Ленивый синглтон: строится при первом вызове, дальше возвращается тот же объект."""
    resultSummary = chunking(DOCS_DIR, MAX_LEN_CHUNK)

    [chunk_embeddings, faissIndex, bm25] = embeddings(resultSummary.chunks)

    resultSummary.embeddings = chunk_embeddings
    resultSummary.faissIndex = faissIndex
    resultSummary.bm25 = bm25

    return resultSummary
