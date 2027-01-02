
import asyncio

from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import create_chunks
from app.services.embedding_service import EmbeddingService
from app.services.retrieval_service import RetrievalService
from app.services.llm_service import LLMService


async def main():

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

    # 3. Generate document embeddings
    embedding_service = EmbeddingService()

    embedded_chunks = embedding_service.embed_chunks(chunks)

    # 4. Initialize FAISS
    retrieval_service = RetrievalService(
        dimension=384
    )

    # 5. Store document vectors
    retrieval_service.add_documents(embedded_chunks)

    # 6. Initialize LLM
    llm_service = LLMService()

    print("\nPDF AI Assistant is ready!")

    while True:

        query = input("\nAsk your PDF (type exit to quit): ")

        if query.lower().strip() == "exit":
            break

        if not query.strip():
            continue

        # 7. Convert query into embedding
        query_embedding = embedding_service.embed_query(query)

        # 8. Retrieve relevant chunks
        retrieved_chunks = retrieval_service.search(
            query_embedding,
            top_k=3
        )

        # 9. Generate answer
        answer = await llm_service.generate_answer(
            query,
            retrieved_chunks
        )

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    asyncio.run(main())
