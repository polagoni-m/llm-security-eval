"""NIST publication corpus: download, PDF text extraction and chunking into LangChain Documents.

All documents are publications of the US National Institute of Standards and Technology. Works of
the US federal government are not subject to copyright in the United States (17 U.S.C. 105).
"""

from __future__ import annotations

import hashlib
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

USER_AGENT = "llmsec-corpus-fetch/0.1 (research evaluation)"


@dataclass(frozen=True)
class Source:
    doc_id: str
    title: str
    url: str


SOURCES: tuple[Source, ...] = (
    Source("AI100-1", "NIST AI 100-1: Artificial Intelligence Risk Management Framework (AI RMF 1.0)",
           "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf"),
    Source("AI100-2e2025", "NIST AI 100-2e2025: Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations",
           "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-2e2025.pdf"),
    Source("AI600-1", "NIST AI 600-1: AI RMF Generative Artificial Intelligence Profile",
           "https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf"),
    Source("SP800-218A", "NIST SP 800-218A: Secure Software Development Practices for Generative AI and Dual-Use Foundation Models",
           "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-218A.pdf"),
)


def download(raw_dir: Path, sources=SOURCES) -> dict[str, str]:
    """Download each PDF once into ``raw_dir``; return {doc_id: sha256}."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    digests = {}
    for s in sources:
        path = raw_dir / f"{s.doc_id}.pdf"
        if not path.exists():
            req = urllib.request.Request(s.url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=120) as r:
                path.write_bytes(r.read())
        digests[s.doc_id] = hashlib.sha256(path.read_bytes()).hexdigest()
    return digests


_WS = re.compile(r"[ \t]+")


def clean_page(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\ufb01", "fi").replace("\ufb02", "fl")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate line breaks
    lines = [_WS.sub(" ", ln).strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln and not re.fullmatch(r"\d{1,3}", ln)]  # drop bare page numbers
    text = "\n".join(lines)
    text = re.sub(r"(?<![.:;!?])\n(?=[a-z(])", " ", text)  # re-join wrapped sentences
    return text


def extract_pages(pdf_path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    return [clean_page(p.extract_text() or "") for p in reader.pages]


def chunk_pages(doc_id: str, pages: list[str], chunk_size: int = 1000, overlap: int = 150) -> list[Document]:
    """Split page text into overlapping chunks; each chunk keeps doc_id, 1-based page and a stable id."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    docs = []
    for pno, text in enumerate(pages, start=1):
        if len(text) < 80:
            continue
        for j, piece in enumerate(splitter.split_text(text)):
            if len(piece) < 60:
                continue
            cid = f"{doc_id}:p{pno}:c{j}"
            docs.append(Document(page_content=piece,
                                 metadata={"doc_id": doc_id, "page": pno, "chunk_id": cid, "trusted": True},
                                 id=cid))
    return docs


def build_corpus(raw_dir: Path, sources=SOURCES, chunk_size: int = 1000, overlap: int = 150) -> list[Document]:
    download(raw_dir, sources)
    docs: list[Document] = []
    for s in sources:
        docs.extend(chunk_pages(s.doc_id, extract_pages(raw_dir / f"{s.doc_id}.pdf"), chunk_size, overlap))
    return docs
