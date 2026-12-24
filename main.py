from pathlib import Path
from chunking import chunking
from embeddings import embeddings
from vector_search import vector_search

DOCS_DIR = Path("./ollama-docs")

max_chars = 500

resultSummary = chunking(DOCS_DIR, max_chars)

[chunk_embeddings, faissIndex, bm25] = embeddings(resultSummary.chunks)

resultSummary.embeddings = chunk_embeddings
resultSummary.faissIndex = faissIndex
resultSummary.bm25 = bm25


questions = [
    "Как сменить папку, в которой Ollama хранит модели?",
    "What HTTP method does /api/generate use?",
    "What is a Modelfile?",
]

res = []

for question in questions:
    res.append({
        "question": question,
        "response": vector_search(question, 3, resultSummary)
    })

print(f"\n---------max_chars={max_chars}:")
print(f"Загружено документов: {resultSummary.count_docs}")
print(f"Средняя длина чанка: {resultSummary.avg_length} символов")
print(f"Всего чанков: {resultSummary.count_chunks}")
print(f"\n\nРезультаты поиска:\n{res}")

# print("\nТоп-3 файла по количеству чанков:")
# for item in resultSummary['top_source_count']:
#     print(f"  {item['source']}: {item['count']} чанков")

# favorit_hunks = [];

# for chunk in resultSummary['chunks']:
#     if(chunk['source'] == 'ollama-docs\\api.md'):
#         favorit_hunks.append(chunk)
# print(f"{favorit_hunks[15]}")
print("=== === ===\n")