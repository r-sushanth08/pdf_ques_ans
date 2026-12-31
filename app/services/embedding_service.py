from sentence_transformers import SentenceTransformer


class EmbeddingService:

    def __init__(self):
        self.model = SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2"
        )

    def embed_chunks(self, chunks: list[dict]) -> list[dict]:

        if not chunks:
            return []

        texts = [chunk["text"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        results = []

        for chunk, embedding in zip(chunks, embeddings):

            results.append({
                "chunk_id": chunk["chunk_id"],
                "page_number": chunk["page_number"],
                "text": chunk["text"],
                "embedding": embedding
            })

        return results

    def embed_query(self, query: str):

        return self.model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True
        )
