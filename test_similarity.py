
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

sentences = [
    "Machine learning is a branch of artificial intelligence.",
    "ML is a field of AI.",
    "I enjoy playing football."
]

embeddings = model.encode(
    sentences,
    normalize_embeddings=True
)

similarity = np.dot(
    embeddings,
    embeddings.T
)

print(np.round(similarity, 3))