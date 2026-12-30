from unittest.mock import MagicMock, patch

import pytest

from backend.app.file_handlers.file_extractor import PdfExtractor, Section


@pytest.fixture
def mock_pdf_factory():
    """Fixture to simulate aa PDF file opened with pymupdf.open()"""

    def create_pdf(pages):
        mock_doc = MagicMock()

        mock_doc.pages = MagicMock(side_effect=lambda *args, **kwargs: iter(pages))
        mock_doc.__len__.return_value = len(pages)

        return mock_doc

    with patch("backend.app.file_handlers.file_extractor.pymupdf.open") as mock_open:
        yield mock_open, create_pdf


def test_init_success(mock_pdf_factory):
    """Test PdfExtractor initialization on success case"""
    mock_open, create_pdf = mock_pdf_factory

    path = "mock_file.pdf"
    mock_open.return_value = create_pdf([])

    extractor = PdfExtractor(path)
    mock_open.assert_called_once_with(path)

    assert extractor._path == path


def test_init_fail():
    """Test PdfExtractor initialization on fail case"""
    with (
        patch(
            "backend.app.file_handlers.file_extractor.pymupdf.open",
            side_effect=Exception("Failed to open file"),
        ),
        pytest.raises(Exception, match="Failed to open file"),
    ):
        PdfExtractor("invalid_file.pdf")


def test_get_pages_empty_page(mock_pdf_factory):
    """Test method get_pages() without content on its page"""
    mock_open, create_pdf = mock_pdf_factory

    page = MagicMock(spec=["number", "get_text"])
    page.number = 0
    page.get_text.return_value = ""

    mock_open.return_value = create_pdf([page])

    expected_result = [{"page": 1, "text": ""}]

    extractor = PdfExtractor("no_content_file.pdf")
    pages = extractor.get_pages()

    assert pages == expected_result


def test_get_pages_empty_pdf(mock_pdf_factory):
    """Test method get_pages() with an empty PDF"""
    mock_open, create_pdf = mock_pdf_factory
    mock_open.return_value = create_pdf([])

    extractor = PdfExtractor("empty_file.pdf")
    pages = extractor.get_pages()

    expected_result = []

    assert pages == expected_result


def test_get_pages(mock_pdf_factory):
    """Test method get_pages()"""
    mock_open, create_pdf = mock_pdf_factory

    page1 = MagicMock(spec=["number", "get_text"])
    page1.number = 0
    page1.get_text.return_value = "Hello, world!"

    page2 = MagicMock(spec=["number", "get_text"])
    page2.number = 1
    page2.get_text.return_value = "Second page."

    mock_open.return_value = create_pdf([page1, page2])

    expected_result = [{"page": 1, "text": "Hello, world!"}, {"page": 2, "text": "Second page."}]

    extractor = PdfExtractor("mock_file.pdf")
    pages = extractor.get_pages()

    assert pages == expected_result


def test_get_section(mock_pdf_factory):
    """Test method get_section()"""
    mock_open, create_pdf = mock_pdf_factory

    page1 = MagicMock(spec=["number", "get_text"])
    page1.number = 0
    page1.get_text.return_value = "Hello, world!"

    page2 = MagicMock(spec=["number", "get_text"])
    page2.number = 1
    page2.get_text.return_value = "Second page."

    mock_open.return_value = create_pdf([page1, page2])

    extractor = PdfExtractor("mock_file.pdf")
    sections = list(extractor.get_section())

    assert len(sections) == 2

    section = sections[0]

    assert isinstance(section, Section)
    assert section.file_name == "mock_file.pdf"
    assert section.total_pages == 2

    assert section.page == 1
    assert section.section is None
    assert section.text == "Hello, world!"

    assert sections[1].page == 2
    assert sections[1].text == "Second page."


def test_get_section_empty_pdf(mock_pdf_factory):
    """Test method get_section() with an empty PDF"""
    mock_open, create_pdf = mock_pdf_factory

    mock_open.return_value = create_pdf([])

    extractor = PdfExtractor("empty_file.pdf")
    sections = list(extractor.get_section())

    assert len(sections) == 0


def test_get_section_empty_page(mock_pdf_factory):
    """Test method get_section() with no content in page"""
    mock_open, create_pdf = mock_pdf_factory

    page = MagicMock(spec=["number", "get_text"])
    page.number = 0
    page.get_text.return_value = ""

    mock_open.return_value = create_pdf([page])
    file_name = "empty_page_file.pdf"

    extractor = PdfExtractor(file_name)
    sections = list(extractor.get_section())

    assert len(sections) == 1

    section = sections[0]
    assert isinstance(section, Section)
    assert section.file_name == file_name
    assert section.total_pages == 1

    assert section.page == 1
    assert section.section is None
    assert section.text == ""
