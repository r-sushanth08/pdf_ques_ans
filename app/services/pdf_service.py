import fitz


def extract_text_from_pdf(filepath: str) -> list[dict]:

    try:
        document = fitz.open(filepath)

        if document.is_encrypted:
            raise ValueError("Encrypted PDFs are not supported.")

        if len(document) == 0:
            raise ValueError("PDF contains no pages.")

        extracted_pages = []

        try:
            for page_number, page in enumerate(document, start=1):

                text = page.get_text("text").strip()

                if not text:
                    continue

                extracted_pages.append({
                    "page_number": page_number,
                    "text": text
                })

        finally:

            document.close()

        if not extracted_pages:
            raise ValueError(
                "no extracted text found"
            )

        return extracted_pages

    except fitz.FileDataError as error:
        
        raise ValueError("Invalid or corrupted PDF.") from error
