from pathlib import Path
from chunking import chunking
from grab_documents import grab_documents
from split_document_list_to_chunks import split_document_list_to_chunks
from collections import Counter, defaultdict


DOCS_DIR = Path("./ollama-docs")
# DOCS_DIR = Path("./ollama-docs/api.md")






for max_chars in [200, 800, 3000]:

    resultSummary = chunking(DOCS_DIR, max_chars)

    

    print(f"\n---------max_chars={max_chars}:")
    print(f"Загружено документов: {resultSummary['count_docs']}")
    print(f"Средняя длина чанка: {resultSummary['avg_length']} символов")
    print(f"Всего чанков: {resultSummary['count_chunks']}")

    # print("\nТоп-3 файла по количеству чанков:")
    # for item in resultSummary['top_source_count']:
    #     print(f"  {item['source']}: {item['count']} чанков")

    # favorit_hunks = [];

    # for chunk in resultSummary['chunks']:
    #     if(chunk['source'] == 'ollama-docs\\api.md'):
    #         favorit_hunks.append(chunk)
    # print(f"{favorit_hunks[15]}")
    print("=== === ===\n")