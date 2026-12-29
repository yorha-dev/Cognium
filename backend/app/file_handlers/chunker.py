from dataclasses import dataclass

from .file_extractor import Section


@dataclass
class Chunk:
    file_name: str
    index: int
    page: int | None
    section: int | None
    size: int
    text: str


# Change chunker character-based to token-based
def chunker(provider: list[Section], chunk_size=512, overlap=32):
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    index = 0
    for bucket in provider:
        total = len(bucket.text)
        offset = 0

        while offset < total:
            if offset != 0 and overlap > 0:
                offset -= overlap

            end = min(offset + chunk_size, total)
            chunk = bucket.text[offset:end]

            yield Chunk(
                file_name=bucket.file_name,
                index=index,
                page=bucket.page,
                section=bucket.section,
                size=len(chunk),
                text=chunk,
            )

            index += 1
            offset += chunk_size
