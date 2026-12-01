
from pathlib import Path
import logging

import pymupdf


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"


# Known document IDs for our two bakery PDFs.
DOCUMENT_ID_MAP = {
    "03_Business_Policies_Admin_Panel_Guide.pdf": "DOC-POL-003",
    "02_Product_Catalog_Recipes_Allergen_Guide.pdf": "DOC-CAT-002",
}


def load_pdf_documents(
    documents_dir: Path = DOCUMENTS_DIR,
) -> list[dict]:
    """
    Load PDF documents and extract text page by page.

    Each page is returned separately with metadata.
    Page numbers are 1-based.
    """

    documents_dir = Path(documents_dir)

    if not documents_dir.exists():
        raise FileNotFoundError(
            f"Documents directory does not exist: {documents_dir}"
        )

    pdf_files = sorted(documents_dir.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {documents_dir}"
        )

    all_pages = []

    for pdf_path in pdf_files:
        logger.info("Loading PDF: %s", pdf_path.name)

        document_id = DOCUMENT_ID_MAP.get(
            pdf_path.name,
            pdf_path.stem.upper().replace(" ", "-"),
        )

        try:
            with pymupdf.open(pdf_path) as pdf:
                if pdf.is_encrypted:
                    raise ValueError("PDF is password protected.")

                total_pages = len(pdf)

                for page_index, page in enumerate(pdf):
                    page_text = page.get_text("text", sort=True).strip()

                    if not page_text:
                        logger.warning(
                            "Empty page skipped: %s, page %s",
                            pdf_path.name,
                            page_index + 1,
                        )
                        continue

                    page_record = {
                        "content": page_text,
                        "metadata": {
                            "document_id": document_id,
                            "document_name": pdf_path.name,
                            "page_number": page_index + 1,
                            "total_pages": total_pages,
                            "file_path": str(pdf_path),
                            "source_type": "pdf",
                        },
                    }

                    all_pages.append(page_record)

        except Exception as exc:
            raise RuntimeError(
                f"Failed to process PDF '{pdf_path.name}': {exc}"
            ) from exc

        logger.info(
            "Loaded PDF: %s | Total pages: %s",
            pdf_path.name,
            total_pages,
        )

    if not all_pages:
        raise ValueError(
            "No readable text was extracted from the PDF documents."
        )

    return all_pages


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    pages = load_pdf_documents()

    print("\nPDF DOCUMENT LOADING REPORT")
    print("=" * 50)

    print(f"Total extracted pages: {len(pages)}")

    for page in pages:
        metadata = page["metadata"]

        print("\nDocument:", metadata["document_name"])
        print("Document ID:", metadata["document_id"])
        print("Page:", metadata["page_number"])
        print("Characters:", len(page["content"]))
        print("-" * 50)

    print("\nPDF loading completed.")
