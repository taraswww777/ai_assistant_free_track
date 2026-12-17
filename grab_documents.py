from pathlib import Path

def grab_documents(pathString:Path) -> list:
    """
    Вернёт:
        Список ".md", ".mdx"
    """
    
    documents = []
    for path in sorted(pathString.rglob("*")):
        if path.suffix.lower() in {".md", ".mdx"}:
            text = path.read_text(encoding="utf-8")
            documents.append({"path": str(path), "text": text})

    return documents