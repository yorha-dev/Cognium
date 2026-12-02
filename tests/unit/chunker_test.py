import pytest

from backend.app.file_handlers.file_extractor import Section
from backend.app.file_handlers.chunker import chunker


@pytest.mark.parametrize(
    ("n_section", "content_size", "chunk_size", "overlap", "expected_chunks"),
    [
        (0, 0, 512, 32, 0),
        (1, 256, 512, 32, 1),
        (1, 512, 512, 32, 1),
        (1, 513, 512, 32, 2),
        (1, 1024, 512, 32, 3),
        (2, 512, 512, 32, 2),
        (2, 512, 1024, 32, 2),
        (2, 1024, 512, 32, 6)
    ]
)
def test_chunker_boundaries(
    n_section,
    content_size,
    chunk_size,
    overlap,
    expected_chunks
):
    """Test cunker() boundaries and behavior"""
    sections = [
        Section(
            file_name="mock_file.txt",
            text="a" * content_size,
            total_pages=n_section,
            page=i,
            section=i
        ) for i in range(n_section)
    ]

    chunks = list(
        chunker(sections, chunk_size=chunk_size, overlap=overlap)
    )

    assert len(chunks) == expected_chunks

    for i, chunk in enumerate(chunks):
        assert chunk.file_name == "mock_file.txt"
        assert chunk.index == i
        assert chunk.size == len(chunk.text)
        assert len(chunk.text) <= chunk_size

@pytest.mark.parametrize(
    ("chunk_size"),
    [
        0,
        -1
    ]
)
def test_chunker_invalid_chunk_size(chunk_size):
    """Test the exception when chunk_size is zero or negative"""
    sections = [
        Section(
            file_name="mock_file.txt",
            total_pages=1,
            page=1,
            section=1,
            text="a" * 512
        )
    ]

    with pytest.raises(ValueError, match="chunk_size must be greater than zero"):
        list(chunker(sections, chunk_size=chunk_size))

@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (512, -1),
        (512, 512),
        (256, 512)
    ]
)
def test_chunker_invalid_overlap(chunk_size, overlap):
    """Test chunker() overlap boundaries"""
    sections = [
        Section(
            file_name="mock_file.txt",
            total_pages=1,
            page=1,
            section=1,
            text="a" * 512
        )
    ]

    with pytest.raises(
        ValueError, match="overlap must be non-negative and smaller than chunk_size"
    ):
        list(chunker(sections, chunk_size=chunk_size, overlap=overlap))


def test_chunker_content_preservation():
    """Test chunker() content preservation"""
    content = "abcdefghijklmnopq"

    sections = [
        Section(
            file_name="mock_file.txt",
            total_pages=3,
            page=2,
            section=4,
            text=content
        )
    ]

    chunks = list(
        chunker(sections, chunk_size=10, overlap=3)
    )

    assert [chunk.text for chunk in chunks] == [
        "abcdefghij",
        "hijklmnopq"
    ]

    assert chunks[0].file_name == "mock_file.txt"
    assert chunks[0].page == 2
    assert chunks[0].section == 4
    assert chunks[0].size == 10

    assert chunks[0].text[-3:] == chunks[1].text[:3]


def test_chunker_empty_section():
    """Test chunker() with no text"""
    sections = [
        Section(
            file_name="mock_file.txt",
            total_pages=1,
            page=1,
            section=1,
            text=""
        )
    ]

    chunks = list(chunker(sections))

    assert len(chunks) == 0
