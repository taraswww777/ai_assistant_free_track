from faiss import IndexFlatIP
import numpy as np
from embed_model import embed_model
from my_types import ResultSummary, SearchResultItem

def vector_search(
        question: str,
        top_k: int = 3,
        resultSummary: ResultSummary = {}, 
    ) -> list[SearchResultItem]:
    """Возвращает top_k чанков, наиболее близких к запросу по смыслу."""

    
    # 1. Считаем эмбеддинг запроса
    query_emb = embed_model.encode(
        [question],
        normalize_embeddings=True,
    ).astype(np.float32)

    # 2. Ищем ближайших соседей
    scores, indices = resultSummary.faissIndex.search(query_emb, top_k)

    # 3. Собираем результат с метаданными
    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append(SearchResultItem(
            chunk = resultSummary.chunks[idx],
            score = float(score),
        ))
    

    return results