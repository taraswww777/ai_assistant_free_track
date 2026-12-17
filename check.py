import sys
import numpy
import requests
import sentence_transformers
import faiss
import torch

print("Python:", sys.version.split()[0])
print("numpy:", numpy.__version__)
print("requests:", requests.__version__)
print("sentence-transformers:", sentence_transformers.__version__)
print("faiss:", faiss.__version__)
print("torch version:", torch.__version__)
print("CUDA available?", torch.cuda.is_available())
