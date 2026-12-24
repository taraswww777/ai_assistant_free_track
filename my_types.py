from dataclasses import dataclass
from typing import Any, TypedDict
from faiss import IndexFlatIP
import numpy as np
from rank_bm25 import BM25Okapi

@dataclass
class Chunk(TypedDict):
    text: str
    source: str
    embedding: np.ndarray[Any, np.dtype[np.float32]] | None

@dataclass
class DocumentItem():
    path: str
    text: str

@dataclass
class SourceCount:
    source: str
    count: int

@dataclass
class ResultSummary:
    documents: list[DocumentItem]
    chunks: list[Chunk]
    count_docs: int | None
    count_chunks: int | None
    avg_length: int | None
    top_source_count: list[SourceCount]
    embeddings: Any | None
    faissIndex: IndexFlatIP | None
    bm25: BM25Okapi | None

@dataclass
class SearchResultItem:
    chunk: Chunk
    score: float
    cosine: float
    bm25: float
