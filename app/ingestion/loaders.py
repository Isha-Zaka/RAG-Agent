import logging
from pathlib import Path
import pymupdf
from docx import Document as WordDocument
from langchain_core.documents import Document

logger = logging.getLogger(__name__)
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def load_pdf(path: Path, source: str) -> list[Document]:
    documents = []
    with pymupdf.open(path) as pdf:
        for number, page in enumerate(pdf, start=1):
            text = page.get_text(sort=True).strip()
            if not text:
                logger.warning("No extractable text: %s page %s", source, number)
                continue
            documents.append(Document(page_content=text, metadata={
                "source": source, "file_type": "pdf", "page": number
            }))
    return documents


def load_docx(path: Path, source: str) -> list[Document]:
    word = WordDocument(path)
    sections = []
    for block in word.iter_inner_content():
        if hasattr(block, "text"):
            if block.text.strip():
                sections.append(block.text)
        elif hasattr(block, "rows"):
            for row in block.rows:
                sections.append(" | ".join(cell.text.strip() for cell in row.cells))
    return [Document(page_content="\n".join(sections), metadata={
        "source": source, "file_type": "docx"
    })]


def load_text(path: Path, source: str) -> list[Document]:
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata={
        "source": source, "file_type": path.suffix.lower().lstrip(".")
    })]


def load_documents(directory: Path) -> list[Document]:
    if not directory.is_dir():
        raise ValueError(f"Document directory not found: {directory}")
    documents = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        extension = path.suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            continue
        source = path.relative_to(directory).as_posix()
        if extension == ".pdf":
            loaded = load_pdf(path, source)
        elif extension == ".docx":
            loaded = load_docx(path, source)
        else:
            loaded = load_text(path, source)
        documents.extend(doc for doc in loaded if doc.page_content.strip())
    return documents
