from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TextIO, override

import pymupdf
from config import PLATFORM_SLASH

TEXT_EXTENSIONS = frozenset(
    (
        "txt",
        "text",
        "md",
        "markdown",
        "csv",
        "tsv",
        "json",
        "log",
    )
)


@dataclass
class Section:
    file_name: str
    total_pages: int | None
    page: int | None
    section: int | None
    text: str


class FileExtractor(ABC):
    @abstractmethod
    def get_section(self): ...

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class PdfExtractor(FileExtractor):
    def __init__(self, path: str):
        self._path = path

        try:
            self._file = pymupdf.open(path)
        except Exception as err:
            raise err

    def get_info(self) -> dict:
        raise NotImplementedError

    def get_pages(self) -> list[dict]:
        result = []

        for page in self._file.pages():
            result.append({"page": page.number + 1, "text": page.get_text()})

        return result

    @override
    def get_section(self):
        for page in self._file.pages():
            yield Section(
                file_name=self._path.split(PLATFORM_SLASH)[-1],
                total_pages=len(self._file),
                page=page.number + 1,
                section=None,
                text=page.get_text(),
            )

    @override
    def close(self) -> None:
        file = getattr(self, "_file", None)

        if file is not None:
            file.close()


class PlainTxtExtractor(FileExtractor):
    _file: TextIO | None = None

    def __init__(self, path) -> None:
        self._path = path
        self._file = open(path, encoding="utf-8")  # noqa: SIM115

    def __del__(self) -> None:
        self.close()

    @override
    def get_section(self):
        file = self._file

        if file is None:
            raise ValueError("Text file is not open")

        section = 0
        while True:
            buffer = file.read(4096)
            section += 1

            if not buffer:
                break

            yield Section(
                file_name=self._path.split(PLATFORM_SLASH)[-1],
                total_pages=None,
                page=None,
                section=section,
                text=buffer,
            )

    @override
    def close(self) -> None:
        file = getattr(self, "_file", None)

        if file is not None and not file.closed:
            file.close()


class Extractor:
    @staticmethod
    def get(path: str) -> FileExtractor:
        extension = path.rsplit(".", 1)[-1].lower() if "." in path else ""

        if extension == "pdf":
            return PdfExtractor(path)

        if extension in TEXT_EXTENSIONS:
            return PlainTxtExtractor(path)

        raise ValueError(f"Unsupported file type: .{extension or 'unknown'}")
