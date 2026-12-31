
from app.services.pdf_service import extract_text_from_pdf
from app.services.chunking_service import create_chunks


filepath = "data/uploads/sample.pdf"

pages = extract_text_from_pdf(filepath)

chunks = create_chunks(
    pages,
    chunk_size=500,
    overlap=100
)

print("Total chunks:", len(chunks))

for chunk in chunks[:5]:
    print("\nChunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Text:", chunk["text"])
