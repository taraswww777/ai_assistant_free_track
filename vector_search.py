import re
import numpy as np
from embed_model import embed_model
from my_types import ResultSummary, SearchResultItem

RRF_K = 60  # константа RRF: гасит вклад дальних рангов
POOL = 20   # сколько кандидатов брать из каждого списка до слияния


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def vector_search(
        question: str,
        top_k: int = 3,
        resultSummary: ResultSummary = None,
    ) -> list[SearchResultItem]:
    """Возвращает top_k чанков по гибриду: векторы + BM25 (RRF)."""

    # 1. Векторный поиск: берём пул кандидатов POOL (не top_k!)
    query_emb = embed_model.encode(
        [question],
        normalize_embeddings=True,
    ).astype(np.float32)
    scores, indices = resultSummary.faissIndex.search(query_emb, POOL)

    vec_scores = {
        idx: float(score)
        for score, idx in zip(scores[0], indices[0])
        if idx != -1  # FAISS возвращает -1, если соседей меньше POOL
    }

    # 2. BM25 по всем чанкам: тоже пул POOL, и только с ненулевыми скорами
    bm25_scores = resultSummary.bm25.get_scores(tokenize(question))
    bm25_ranked = np.argsort(bm25_scores)[::-1]
    bm25_top = [int(idx) for idx in bm25_ranked[:POOL] if bm25_scores[idx] > 0]

    # 3. RRF: складываем вклады из обоих списков (ранги с 1)
    rrf: dict[int, float] = {}
    for rank, idx in enumerate(vec_scores, start=1):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank)
    for rank, idx in enumerate(bm25_top, start=1):
        rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (RRF_K + rank)

    # 4. Собираем результат, отсортированный по RRF, отдаём top_k
    results = []
    for idx, rrf_score in sorted(rrf.items(), key=lambda item: item[1], reverse=True)[:top_k]:
        results.append(SearchResultItem(
            chunk=resultSummary.chunks[idx],
            score=rrf_score,
            cosine=vec_scores.get(idx),      # None, если чанк пришёл только от BM25
            bm25=float(bm25_scores[idx]),
        ))
    return results
