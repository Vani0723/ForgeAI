"""Load an arbitrary document folder and chunk it.

Supported: .pdf .txt .md .csv .tsv .json .html/.htm .docx (if python-docx) .xlsx (if openpyxl).
Unknown files are skipped with a warning instead of crashing an unattended run.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .schemas import RetrievalConfig


@dataclass
class Document:
    name: str
    path: Path
    kind: str                      # pdf | text | csv | docx | json | html | xlsx
    text: str
    pages: int | None = None
    table: pd.DataFrame | None = None
    sha256: str = ""

    @property
    def words(self) -> int:
        return len(self.text.split())


@dataclass
class Chunk:
    id: str                        # "<doc name>#<index>"
    doc: str
    index: int
    text: str
    section: str = ""
    kind: str = "text"
    meta: dict = field(default_factory=dict)

    def render(self) -> str:
        head = f"[{self.id}]"
        if self.section:
            head += f" (section: {self.section})"
        return f"{head}\n{self.text}"


# --------------------------------------------------------------------------- loading
def _clean(text: str) -> str:
    text = text.replace("\r", "\n").replace(" ", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate line breaks
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _read_pdf(path: Path) -> tuple[str, int]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(p.extract_text() or "") for p in reader.pages]
    return "\n\n".join(pages), len(pages)


def _read_html(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    raw = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", raw, flags=re.S | re.I)
    raw = re.sub(r"<br\s*/?>|</p>|</h\d>|</li>|</tr>", "\n", raw, flags=re.I)
    return re.sub(r"<[^>]+>", " ", raw)


def _table_text(df: pd.DataFrame, max_rows: int = 40) -> str:
    return df.head(max_rows).to_csv(index=False)


def load_folder(folder: str | Path, warn=print) -> list[Document]:
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"document folder not found: {folder}")
    docs: list[Document] = []
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        if path.name.startswith(".") or path.name.lower() in {"brief.txt", "brief.md", "synthesis_prompts.md"}:
            continue
        ext = path.suffix.lower()
        try:
            table = None
            pages = None
            if ext == ".pdf":
                text, pages = _read_pdf(path)
                kind = "pdf"
            elif ext in {".txt", ".md", ".rst"}:
                text, kind = path.read_text(encoding="utf-8", errors="ignore"), "text"
            elif ext in {".csv", ".tsv"}:
                table = pd.read_csv(path, sep="\t" if ext == ".tsv" else None, engine="python")
                text, kind = _table_text(table), "csv"
            elif ext == ".xlsx":
                table = pd.read_excel(path)
                text, kind = _table_text(table), "csv"
            elif ext == ".json":
                obj = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                    table = pd.DataFrame(obj)
                    text, kind = _table_text(table), "csv"
                else:
                    text, kind = json.dumps(obj, indent=1, ensure_ascii=False), "json"
            elif ext in {".html", ".htm"}:
                text, kind = _read_html(path), "html"
            elif ext == ".docx":
                import docx  # python-docx

                d = docx.Document(str(path))
                text, kind = "\n".join(p.text for p in d.paragraphs), "docx"
            else:
                warn(f"  skipping unsupported file: {path.name}")
                continue
        except Exception as e:  # noqa: BLE001 - one bad file must not kill the run
            warn(f"  could not read {path.name}: {e}")
            continue
        text = _clean(text)
        if not text and table is None:
            warn(f"  {path.name} contains no extractable text (scanned PDF?) - skipped")
            continue
        rel = str(path.relative_to(folder)).replace("\\", "/")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        docs.append(Document(name=rel, path=path, kind=kind, text=text, pages=pages, table=table, sha256=sha))
    if not docs:
        raise ValueError(f"no readable documents in {folder}")
    return docs


# --------------------------------------------------------------------------- chunking
_NUMBERED_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[IVX]+\.|(?:Section|Article|Part|Annex|Appendix)\s+[\dA-Z]+[.:]?)\s+[A-Z]")


def _is_heading(line: str) -> bool:
    """Conservative heading detector: false negatives are cheap, false positives split sentences."""
    line = line.strip()
    words = line.split()
    if not words or len(line) > 90 or len(words) > 10:
        return False
    if line.startswith("#"):  # markdown heading: works for every script
        return True
    if _NUMBERED_RE.match(line):
        return not line.endswith((".", ",", ";"))
    if line.endswith((".", ",", ";")):
        return False
    letters = [c for c in line if c.isalpha()]
    if len(letters) >= 4 and all(c.isupper() for c in letters):
        return True
    significant = [w for w in words if w[:1].isalpha() and len(w) > 3]
    return 1 <= len(words) <= 7 and bool(significant) and all(w[0].isupper() for w in significant)


# sentence ends: Latin punctuation before a capital/digit, or the Devanagari danda (।) used in Hindi/Marathi
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])|(?<=[।॥])\s*")


def _split_units(text: str) -> list[tuple[str, str]]:
    """Return (section, sentence) pairs, tracking the most recent heading line by line."""
    units: list[tuple[str, str]] = []
    section = ""
    buf: list[str] = []

    def flush() -> None:
        if buf:
            body = " ".join(buf)
            units.extend((section, s.strip()) for s in _SENT_SPLIT.split(body) if s.strip())
            buf.clear()

    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            flush()
            continue
        if _is_heading(line):
            flush()
            section = line.lstrip("#").strip()[:80]
            continue
        if re.match(r"^[-*•●]\s+", line):  # bullet: its own unit
            flush()
        buf.append(line)
    flush()
    return units


def chunk_document(doc: Document, cfg: RetrievalConfig) -> list[Chunk]:
    if doc.table is not None:
        return _chunk_table(doc, cfg.csv_rows_per_chunk)
    units = _split_units(doc.text)
    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_section = ""
    count = 0

    def flush():
        nonlocal buf, count
        if not buf:
            return
        chunks.append(Chunk(id=f"{doc.name}#{len(chunks)}", doc=doc.name, index=len(chunks),
                            text=" ".join(buf), section=buf_section, kind=doc.kind))
        # overlap: carry the tail of the previous chunk
        tail, tail_words = [], 0
        for u in reversed(buf):
            tail_words += len(u.split())
            if tail_words > cfg.chunk_overlap:
                break
            tail.insert(0, u)
        buf = tail if cfg.chunk_overlap > 0 else []
        count = sum(len(u.split()) for u in buf)

    for section, unit in units:
        n = len(unit.split())
        if section != buf_section and buf:
            flush()
            buf, count = [], 0  # no overlap across sections
        buf_section = section
        if count + n > cfg.chunk_size and buf:
            flush()
        buf.append(unit)
        count += n
    if buf and (not chunks or " ".join(buf) not in chunks[-1].text):
        chunks.append(Chunk(id=f"{doc.name}#{len(chunks)}", doc=doc.name, index=len(chunks),
                            text=" ".join(buf), section=buf_section, kind=doc.kind))
    return chunks


def row_to_text(row: pd.Series) -> str:
    return " | ".join(f"{c}: {row[c]}" for c in row.index if pd.notna(row[c]) and str(row[c]).strip() != "")


def _chunk_table(doc: Document, rows_per_chunk: int) -> list[Chunk]:
    df = doc.table
    rows_per_chunk = max(1, rows_per_chunk if len(df) <= 2000 else max(rows_per_chunk, len(df) // 1000))
    chunks = []
    for start in range(0, len(df), rows_per_chunk):
        part = df.iloc[start : start + rows_per_chunk]
        text = "\n".join(row_to_text(r) for _, r in part.iterrows())
        chunks.append(Chunk(id=f"{doc.name}#{len(chunks)}", doc=doc.name, index=len(chunks), text=text,
                            section=f"rows {start + 1}-{start + len(part)}", kind="csv",
                            meta={"row_start": start, "row_end": start + len(part) - 1}))
    return chunks


def chunk_all(docs: list[Document], cfg: RetrievalConfig) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out += chunk_document(d, cfg)
    return out


def tabular_docs(docs: list[Document]) -> list[Document]:
    return [d for d in docs if d.table is not None]
