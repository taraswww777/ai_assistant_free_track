from typing import TypedDict

from chunk_text import chunk_text

class Chunk(TypedDict):
    text: str
    source: str


def split_document_list_to_chunks(documents:list, max_chars: int = 800)-> list[Chunk]:
    chunks = []
    for doc in documents:
        for chunk in chunk_text(doc["text"], max_chars):
            chunks.append({
                "text": chunk,
                "source": doc["path"],
            })
            
    return chunks




    
    