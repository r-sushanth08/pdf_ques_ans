
import faiss
import numpy as np


class RetrievalService:

    def __init__(self, dimension: int = 384):

        self.dimension = dimension

        self.index = faiss.IndexFlatIP(dimension)

        self.documents = []

    def add_documents(self, embedded_chunks: list[dict]):

        if not embedded_chunks:
            return

        vectors = np.array(
            [chunk["embedding"] for chunk in embedded_chunks],
            dtype=np.float32
        )

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError("Invalid embedding dimensions.")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain invalid values.")

        self.index.add(vectors)

        for chunk in embedded_chunks:

            self.documents.append({
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"],
                "text": chunk["text"]
            })

    def search(self, query_embedding, top_k: int = 3):

        if self.index.ntotal == 0:
            return []

        query_vector = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query_vector.shape[1] != self.dimension:
            raise ValueError("Invalid query embedding dimensions.")

        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding contains invalid values.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        scores, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index_position in zip(scores[0], indices[0]):

            if index_position == -1:
                continue

            document = self.documents[index_position]

            results.append({
                **document,
                "similarity_score": float(score)
            })

        return results
