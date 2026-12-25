import requests

from config import LLM_MODEL, OLLAMA_URL


def generate_answer(prompt: str, timeout: int = 120) -> str:
    """Отправляет промпт в Ollama и возвращает сгенерированный ответ."""

    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False,
        },
        timeout=timeout,
    )

    return response.json()["response"].strip()