import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from embed_model import embed_model
from my_types import Chunk


def embeddings(chunks: list[Chunk]):

    # Берём только тексты чанков (метаданные оставим в chunks как есть)
    texts = [c['text'] for c in chunks]

    # Считаем эмбеддинги: на выходе - матрица (N, 384)
    chunk_embeddings = embed_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    dim = chunk_embeddings.shape[1]  # 384
    faissIndex = faiss.IndexFlatIP(dim)
    faissIndex.add(chunk_embeddings)

    print(f"В индексе {faissIndex.ntotal} векторов размерности {dim}") 
    print(f"Размер матрицы эмбеддингов: {chunk_embeddings.shape}")
    print(f"Первый чанк: {chunks[0]['text'][:80]}...")
    print(f"Его эмбеддинг (первые 10 чисел): {chunk_embeddings[0][:10]}")
    print(f"Длина вектора (норма): {np.linalg.norm(chunk_embeddings[0]):.4f}")

    return chunk_embeddings, faissIndex

