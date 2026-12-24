from pathlib import Path
from my_types import DocumentItem

def grab_documents(pathString:Path) -> list[DocumentItem]:
    """
    Вернёт:
        Список [{path: ".md(x)", text: "...."}]
    """
    
    documents: list[DocumentItem] = []
    for path in sorted(pathString.rglob("*")):
        if path.suffix.lower() in {".md", ".mdx"}:
            text = path.read_text(encoding="utf-8")
            documents.append({"path": str(path), "text": text})

    return documents