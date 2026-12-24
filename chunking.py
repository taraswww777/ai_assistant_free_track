from dataclasses import dataclass
from pathlib import Path
from grab_documents import grab_documents
from split_document_list_to_chunks import split_document_list_to_chunks
from collections import Counter, defaultdict
from my_types import ResultSummary, SourceCount



def chunking (pathString:Path, max_chars: int = 800) -> ResultSummary:
    resultSummary:ResultSummary = {}

    documents = grab_documents(pathString)
    chunks = split_document_list_to_chunks(documents, max_chars)

    resultSummary['documents'] = documents
    resultSummary['chunks'] = chunks

    # 1. Суммарная длина текста по файлам
    total_length_per_file = defaultdict(int)
    for chunk in chunks:
        total_length_per_file[chunk['source']] += len(chunk['text'])

    # 2. Количество чанков по файлам
    chunk_count_per_file = Counter(chunk['source'] for chunk in chunks)


    avg_length = sum(len(c['text']) for c in chunks) // len(chunks) if chunks else None

    # 3. Топ-3 файла по количеству чанков
    top_source_count = [
        SourceCount(source=source, count=count)
        for source, count in chunk_count_per_file.most_common(3)
    ]
    
    return ResultSummary(
        documents=documents,
        chunks=chunks,
        count_docs=len(documents),
        count_chunks=len(chunks),
        avg_length=avg_length,
        top_source_count=top_source_count,
        embeddings=None,
        faissIndex=None,
        bm25=None,
    )
