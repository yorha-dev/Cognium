import pytest

from backend.app.file_handlers.file_extractor import PlainTxtExtractor, Section


@pytest.fixture
def temp_file(tmp_path):
    """Factory for creating temporary text files."""

    def create_temp_file(file_name: str, content: str):
        file_path = tmp_path / file_name
        file_path.write_text(content, encoding="utf-8")

        return PlainTxtExtractor(str(file_path)), str(file_path)

    return create_temp_file


def test_init_success(temp_file):
    """Test PlainTxtExtractor init"""
    file_name = "mock_file.txt"

    extractor, file_path = temp_file(file_name, "")
    section = list(extractor.get_section())

    assert extractor._path == file_path
    assert not extractor._file.closed


def test_init_fail():
    """Test PlainTxtExtractor on error"""
    file_name = "invlid_file.txt"

    with pytest.raises(FileNotFoundError):
        PlainTxtExtractor(file_name)


def test_get_section_low_content(temp_file):
    """Test PlainTextExtractor with less than 4096 in a single block"""
    file_name = "mock_file.txt"
    file_content = "Hello, World!"

    extractor, _ = temp_file(file_name, file_content)
    section = list(extractor.get_section())

    assert len(section) == 1
    assert isinstance(section[0], Section)
    assert section[0].file_name == file_name
    assert section[0].page is None
    assert section[0].section == 1
    assert section[0].total_pages is None
    assert section[0].text == file_content

    assert not extractor._file.closed


def test_get_section_2_blocks(temp_file):
    """Test PlainTxtExtractor with more than 4096 of buffer"""
    file_name = "mock_file.txt"
    first_block = "a" * 4096
    second_block = "b" * 4096
    file_content = first_block + second_block

    extractor, _ = temp_file(file_name, file_content)
    sections = list(extractor.get_section())

    assert len(sections) == 2

    section = sections[0]
    assert section.file_name == file_name
    assert section.section == 1
    assert section.text == first_block

    section = sections[1]
    assert section.total_pages is None
    assert section.page is None
    assert section.section == 2
    assert section.text == second_block

    assert not extractor._file.closed


@pytest.mark.parametrize(
    ("content_size", "expected_sections"),
    [
        (0, 0),
        (1, 1),
        (4095, 1),
        (4096, 1),
        (4097, 2),
        (8192, 2),
        (8193, 3),
    ],
)
def test_get_section_buffer_boundaries(
    temp_file,
    content_size,
    expected_sections,
):
    """Test get_section() buffer boundaries"""
    extractor, _ = temp_file(
        "boundary_test.txt",
        "a" * content_size
    )

    sections = list(extractor.get_section())

    assert len(sections) == expected_sections

    assert "".join(section.text for section in sections) == "a" * content_size

    for index, section in enumerate(sections, start=1):
        assert section.section == index
        assert len(section.text) <= 4096

    assert not extractor._file.closed


def test_get_section_unicode_content(temp_file):
    """Test PlainTxtExtractor if extracted text unicode matches"""
    file_name = "unicode_test.txt"
    file_content = "Olá, mundo! 日本語 🚀 áéíóú"

    extractor, _ = temp_file(file_name, file_content)
    sections = list(extractor.get_section())

    assert len(sections) == 1
    assert sections[0].text == file_content
