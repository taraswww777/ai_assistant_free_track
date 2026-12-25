from pathlib import Path
from answer_question import answer_question

questions = [
    "Как сменить папку, в которой Ollama хранит модели?",
    "What HTTP method does /api/generate use?",
    "What is a Modelfile?",
]

for question in questions:
    answer_question(question)
    print("\n\n\n")
