"""Carga de los Markdown, limpieza y chunking con metadatos."""
import re
from pathlib import Path
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

from config import CATEGORIES, CHUNK_OVERLAP, CHUNK_SIZE, DOCS_DIR

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$", re.MULTILINE)
_ANCHOR = re.compile(r"\s*\{\s*#[\w-]+\s*\}\s*$")       # "{ #anchor }" al final de los títulos
_CODE_INCLUDE = re.compile(r"^\{\*.*\*\}\s*$", re.MULTILINE)  # "{* ../docs_src/x.py *}"
_ADMONITION = re.compile(r"^///.*$", re.MULTILINE)       # marcadores "/// tip" y "///"
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")             # <abbr>, <div>, <img>... (se conserva el texto)


def clean_markdown(text: str) -> str:
    text = _CODE_INCLUDE.sub("", text)
    text = _ADMONITION.sub("", text)
    text = _HTML_TAG.sub("", text)
    text = "\n".join(_ANCHOR.sub("", line) if line.startswith("#") else line
                     for line in text.splitlines())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _section_at(text: str, position: int) -> str:
    """Último título que aparece antes de `position`."""
    section = ""
    for match in _HEADING.finditer(text):
        if match.start() > position:
            break
        section = match.group(2).strip()
    return section


def build_splitter() -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name="cl100k_base",
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=RecursiveCharacterTextSplitter.get_separators_for_language(Language.MARKDOWN),
    )


def _find_start(text: str, chunk: str, from_pos: int) -> int:
    """Posición del chunk en el texto. No se usa add_start_index porque el splitter
    recompone los espacios al unir trozos y a menudo devuelve -1."""
    head = chunk[:80]
    pos = text.find(head, from_pos)
    return pos if pos != -1 else text.find(head)


def load_chunks(docs_dir: Path = DOCS_DIR) -> List[Document]:
    splitter = build_splitter()
    chunks: List[Document] = []

    for path in sorted(docs_dir.glob("*.md")):
        text = clean_markdown(path.read_text(encoding="utf-8"))
        title_match = _HEADING.search(text)
        title = title_match.group(2).strip() if title_match else path.stem

        pieces = splitter.split_text(text)
        start = 0
        for i, piece in enumerate(pieces):
            found = _find_start(text, piece, start)
            start = found if found != -1 else start  # si no aparece, hereda la sección anterior
            chunk_id = f"{path.stem}-{i:03d}"  # id estable: reingerir sobrescribe
            chunks.append(Document(
                id=chunk_id,
                page_content=piece,
                metadata={
                    "chunk_id": chunk_id,
                    "source": path.name,
                    "title": title,
                    "section": _section_at(text, start),
                    "category": CATEGORIES.get(path.name, "sin-categoria"),
                    "chunk_index": i,
                    "total_chunks": len(pieces),
                    "char_count": len(piece),
                },
            ))
    return chunks


if __name__ == "__main__":
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    docs = load_chunks()
    tokens = [len(enc.encode(d.page_content)) for d in docs]
    print(f"{len(docs)} chunks de {len({d.metadata['source'] for d in docs})} documentos")
    print(f"tokens por chunk: min={min(tokens)} media={sum(tokens) // len(tokens)} max={max(tokens)}")
