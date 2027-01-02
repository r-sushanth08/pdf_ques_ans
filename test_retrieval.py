
from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import create_chunks
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService


# 1. Extract PDF
pages = extract_text_from_pdf(
    "data/uploads/sample.pdf"
)

# 2. Create chunks
chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=100
)

# 3. Generate embeddings
embedding_service = EmbeddingService()

embedded_chunks = embedding_service.embed_chunks(chunks)

# 4. Initialize retrieval service
retrieval_service = RetrievalService(dimension=384)

# 5. Store document vectors
retrieval_service.add_documents(embedded_chunks)

# 6. Get user question
query = input("\nAsk a question about your PDF: ")

# 7. Convert question into embedding
query_embedding = embedding_service.embed_query(query)

# 8. Retrieve relevant chunks
results = retrieval_service.search(
    query_embedding,
    top_k=3
)

# 9. Display results
for result in results:

    print("\n------------------------")
    print("Page:", result["page_number"])
    print("Chunk:", result["chunk_id"])
    print("Similarity:", round(result["similarity_score"], 3))
    print("Text:", result["text"])
