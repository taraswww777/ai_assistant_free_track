from pathlib import Path
from grab_documents import grab_documents
from split_document_list_to_chunks import split_document_list_to_chunks
from collections import Counter, defaultdict


def chunking (pathString:Path, max_chars: int = 800):
    resultSummary = {}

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


    # Вывод результатов
    resultSummary['count_docs'] = len(documents)
    # print(f"Загружено документов: {len(documents)}")
    resultSummary['count_chunks'] = len(chunks)
    # print(f"Всего чанков: {len(chunks)}")
    if chunks:  # Защита от деления на ноль
        avg_length = sum(len(c['text']) for c in chunks) // len(chunks)
        resultSummary['avg_length'] = avg_length
        # print(f"Средняя длина чанка: {avg_length} символов")


    # print("\nТоп-3 файла по количеству чанков:")
    resultSummary['top_source_count'] = []
    top_3_by_count = chunk_count_per_file.most_common(3)
    for source, count in top_3_by_count:
        resultSummary['top_source_count'].append({'source': source, 'count': count})
        # print(f"  {source}: {count} чанков")

    return resultSummary
