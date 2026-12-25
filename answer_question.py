from functools import lru_cache
from pathlib import Path
from build_prompt import build_prompt
from config import DOCS_DIR, MAX_LEN_CHUNK, PROMPT_TEMPLATE
from stateResultSummary import stateResultSummary
from vector_search import vector_search
from generate_answer import generate_answer


def answer_question(question: str):
    retrieved = vector_search(question, top_k=3, resultSummary=stateResultSummary())

    prompt = build_prompt(question, retrieved)

    print("Промпт:")
    print(prompt[:500], "...\n")

    print("Ответ модели:")
    answer = generate_answer(prompt)
    print(answer)