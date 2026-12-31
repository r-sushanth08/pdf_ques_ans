
from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import create_chunks
from app.services.embedding_service import EmbeddingService

# Step 1: Extract PDF text
pages = extract_text_from_pdf(
    "data/uploads/sample.pdf"
)

# Step 2: Create chunks
chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=100
)

# Step 3: Initialize embedding service
embedding_service = EmbeddingService()

# Step 4: Generate embeddings
embedded_chunks = embedding_service.embed_chunks(chunks)

# Step 5: Inspect results
print("Total chunks:", len(embedded_chunks))

for chunk in embedded_chunks[:3]:

    print("\nChunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Embedding shape:", chunk["embedding"].shape)
    print("First 5 values:", chunk["embedding"][:5])