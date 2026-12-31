from app.services.pdf_service import extract_text_from_pdf

filepath = "data/uploads/sample.pdf"

pages = extract_text_from_pdf(filepath)

for page in pages:
    print(f"\nPage: {page['page_number']}")
    print(page["text"][:300])

