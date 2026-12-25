from config import PROMPT_TEMPLATE
from my_types import SearchResultItem


def build_prompt(question: str, retrieved: list[SearchResultItem]) -> str:
    """Собирает промпт из системной инструкции, контекста и вопроса."""
    context_parts = []
    for r in retrieved:
        context_parts.append(f"[файл: {r.chunk['source']}]\n{r.chunk['text']}")
        pass
    context = "\n\n---\n\n".join(context_parts)
    return PROMPT_TEMPLATE.format(context=context, question=question) 
