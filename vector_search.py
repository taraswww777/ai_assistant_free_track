import re
import numpy as np
from embed_model import embed_model
from my_types import ResultSummary, SearchResultItem

RRF_K = 60

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def vector_search(
        question: str,
        top_k: int = 3,
        resultSummary: ResultSummary = None,
    ) -> list[SearchResultItem]:
    """Возвращает top_k чанков по гибриду: векторы + BM25 (RRF)."""

    # 1. Векторный поиск
    query_emb = embed_model.encode(
        [question],
        normalize_embeddings=True,
    ).astype(np.float32)
    # Ищем ближайших соседей
    scores, indices = resultSummary.faissIndex.search(query_emb, top_k)

    vec_scores = {
        idx: float(score)
        for score, idx in zip(scores[0], indices[0])
        if idx != -1                      # FAISS возвращает -1, если соседей меньше top_k
    }

    # 2. BM25 по всем чанкам
    bm25_scores = resultSummary.bm25.get_scores(tokenize(question))
    bm25_top = np.argsort(bm25_scores)[::-1][:top_k]

    # 3. RRF: складываем вклады из обоих списков
    rrf: dict[int, float] = {}
    for rank, idx in enumerate(vec_scores):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)
    for rank, idx in enumerate(bm25_top):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank + 1)

    # 4. Собираем результат, отсортированный по RRF
    results = []
    for idx, rrf_score in sorted(rrf.items(), key=lambda item: item[1], reverse=True)[:top_k]:
        results.append(SearchResultItem(
            chunk=resultSummary.chunks[idx],
            score=rrf_score,
            cosine=vec_scores.get(idx),
            bm25=float(bm25_scores[idx]),
        ))
    return results
