import faiss
import hashlib
import numpy as np
from pathlib import Path
from rank_bm25 import BM25Okapi
from embed_model import embed_model
from vector_search import tokenize  # тот же токенизатор, что и в поиске!
from my_types import Chunk

CACHE_DIR = Path("./.cache")

def _cache_key(texts: list[str]) -> str:
    # уникальный ключ: хеш всех текстов чанков (быстро, ~миллисекунды на 858 чанков)
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def embeddings(chunks: list[Chunk]):

    texts = [c["text"] for c in chunks]
    key = _cache_key(texts)
    emb_path = CACHE_DIR / f"emb_{key}.npy"
    idx_path = CACHE_DIR / f"index_{key}.faiss"

    # --- Быстрый путь: всё уже посчитано ---
    if emb_path.exists() and idx_path.exists():
        chunk_embeddings = np.load(emb_path)
        faissIndex = faiss.read_index(str(idx_path))
        print(f"Кеш найден ({key}): эмбеддинги и индекс загружены с диска")

        tokenized = [tokenize(c["text"]) for c in chunks]
        bm25 = BM25Okapi(tokenized)

        print(f"В индексе {faissIndex.ntotal} векторов размерности {faissIndex.d}")
        return chunk_embeddings, faissIndex, bm25

    # --- Медленный путь: считаем с нуля ---
    print("Кеша нет — считаем эмбеддинги")
    chunk_embeddings = embed_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype(np.float32)

    dim = chunk_embeddings.shape[1]  # 384
    faissIndex = faiss.IndexFlatIP(dim)
    faissIndex.add(chunk_embeddings)

    # Сохраняем в кеш
    CACHE_DIR.mkdir(exist_ok=True)
    np.save(emb_path, chunk_embeddings)
    faiss.write_index(faissIndex, str(idx_path))
    print(f"Эмбеддинги ({faissIndex.ntotal} x {dim}) и индекс сохранены в {CACHE_DIR}")

    tokenized = [tokenize(c["text"]) for c in chunks]
    bm25 = BM25Okapi(tokenized)

    print(f"Первый чанк: {chunks[0]['text'][:80]}...")
    print(f"Его эмбеддинг (первые 10 чисел): {chunk_embeddings[0][:10]}")
    print(f"Длина вектора (норма): {np.linalg.norm(chunk_embeddings[0]):.4f}")

    return chunk_embeddings, faissIndex, bm25
