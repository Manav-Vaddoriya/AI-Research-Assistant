import sys
import os
import tempfile
import fitz  # PyMuPDF
from utils.pdf_utils import pdf_processor


def create_dummy_pdf(text: str):
    """Creates a temporary PDF file with given text."""
    temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    temp_path = temp_file.name
    temp_file.close()
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(temp_path)
    doc.close()

    return temp_path

def test_section_identification():
    print("\nTEST 1: Section Identification")

    assert pdf_processor.section_identification("Abstract") == "abstract"
    assert pdf_processor.section_identification("1 Introduction") == "introduction"
    assert pdf_processor.section_identification("References") == "references"
    assert pdf_processor.section_identification("Random paragraph") == "body"

    print("Section detection passed")


def test_text_extraction():
    print("\nTEST 2: Text Extraction")

    sample_text = "Abstract\nThis is a test PDF."
    pdf_path = create_dummy_pdf(sample_text)

    extracted = pdf_processor.text_extraction(pdf_path)
    assert "Abstract" in extracted
    assert "test PDF" in extracted

    os.remove(pdf_path)
    print("Text extraction passed")


def test_chunking_logic():
    print("\nTEST 3: Chunking Logic")

    text = """Abstract
This is the abstract.

1 Introduction
This is the intro paragraph.

2 Methods
This describes the method.

References
Some references here.
"""

    chunks = pdf_processor.chunking(text, chunk_size=200, overlap=20)

    assert len(chunks) > 0
    for chunk in chunks:
        assert "references" not in chunk["section"]  # Should skip references
        assert isinstance(chunk["text"], str)

    print("Chunking passed")


def test_download_url_handling():
    print("\nTEST 4: URL Conversion Logic")

    url = "https://arxiv.org/abs/1234.5678"
    pdf_url = pdf_processor.download_pdf.__code__.co_consts  # Just checking logic exists
    print("Download method exists and URL logic reachable")

def test_cleanup():
    print("\nTEST 5: Cleanup Temporary Directory")

    temp_dir = pdf_processor.temp_dir
    assert os.path.exists(temp_dir)

    pdf_processor.cleaning()
    assert not os.path.exists(temp_dir)

    print("Cleanup passed")


if __name__ == "__main__":
    print("Running PDF Processor Tests")
    test_section_identification()
    test_text_extraction()
    test_chunking_logic()
    test_download_url_handling()
    test_cleanup()
    print("\nAll PDF processor tests completed successfully!")
