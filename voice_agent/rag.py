"""Indice RAG locale 100% CPU (Okapi BM25 pure-Python, zero dipendenze esterne) su documenti locali."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".md", ".txt", ".rst", ".toml", ".yaml", ".yml", ".json", ".csv"}
IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "output", "dist", "build"}

_TOKEN_RE = re.compile(r"[a-zA-Z0-9àèéìòùáíóúñçãõâêôüÀÈÉÌÒÙÁÍÓÚÑÇÃÕÂÊÔÜ]{2,}")
_STOPWORDS = {
    "il", "lo", "la", "le", "gli", "un", "una", "uno", "di", "da", "in", "con", "su", "per",
    "tra", "fra", "che", "chi", "cui", "non", "del", "della", "dello", "dei", "delle", "nel",
    "nella", "sul", "sulla", "come", "cosa", "sono", "sei", "siamo", "essere", "avere", "questo",
    "questa", "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "what",
    "how", "why", "when", "where", "about", "into", "your", "have", "has", "not", "but", "can",
}


def _tokenize(text: str) -> list[str]:
    return [tok for tok in _TOKEN_RE.findall(text.lower()) if tok not in _STOPWORDS]


@dataclass(frozen=True)
class DocChunk:
    source: str
    heading: str
    text: str
    tf: Counter[str]
    length: int


class LocalDocIndex:
    """Indicizza file di testo/Markdown in una cartella e li interroga con Okapi BM25 (<1 ms)."""

    def __init__(self, root: Path, chunk_chars: int = 750, overlap_chars: int = 120) -> None:
        self.root = root.expanduser().resolve()
        if not self.root.exists():
            raise FileNotFoundError(f"Cartella o file documenti non trovato: {self.root}")

        self._chunks: list[DocChunk] = []
        self._df: Counter[str] = Counter()
        self.file_count = 0

        files = [self.root] if self.root.is_file() else self._iter_files(self.root)
        for path in files:
            try:
                content = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if not content.strip():
                continue
            self.file_count += 1
            rel = path.name if self.root.is_file() else str(path.relative_to(self.root))
            for heading, chunk_text in self._split_markdown_chunks(content, chunk_chars, overlap_chars):
                tokens = _tokenize(f"{rel} {heading} {chunk_text}")
                if not tokens:
                    continue
                tf = Counter(tokens)
                self._chunks.append(DocChunk(source=rel, heading=heading, text=chunk_text, tf=tf, length=len(tokens)))
                for term in tf:
                    self._df[term] += 1

        self._avgdl = (
            sum(c.length for c in self._chunks) / len(self._chunks) if self._chunks else 1.0
        )

    @property
    def chunk_count(self) -> int:
        return len(self._chunks)

    @staticmethod
    def _iter_files(root: Path) -> list[Path]:
        out: list[Path] = []
        for path in sorted(root.rglob("*")):
            if any(part in IGNORED_DIRS or part.startswith(".") for part in path.relative_to(root).parts):
                continue
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS and path.stat().st_size <= 2_000_000:
                out.append(path)
        return out

    @staticmethod
    def _split_markdown_chunks(text: str, chunk_chars: int, overlap_chars: int) -> list[tuple[str, str]]:
        sections: list[tuple[str, list[str]]] = [("", [])]
        in_fence = False
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("```"):
                in_fence = not in_fence
                sections[-1][1].append(line)
                continue
            if not in_fence and stripped.startswith("#"):
                heading = stripped.lstrip("#").strip()
                sections.append((heading, []))
            else:
                sections[-1][1].append(line)

        chunks: list[tuple[str, str]] = []
        for heading, lines in sections:
            body = "\n".join(lines).strip()
            if not body:
                continue
            if len(body) <= chunk_chars:
                chunks.append((heading, body))
                continue
            start = 0
            step = max(100, chunk_chars - overlap_chars)
            while start < len(body):
                piece = body[start : start + chunk_chars].strip()
                if piece:
                    chunks.append((heading, piece))
                if start + chunk_chars >= len(body):
                    break
                start += step
        return chunks

    def search(self, query: str, top_k: int = 3, k1: float = 1.5, b: float = 0.75) -> str:
        """Restituisce i top_k passaggi più rilevanti per `query` usando Okapi BM25."""
        if not self._chunks:
            return "Nessun documento indicizzato."
        q_terms = _tokenize(query)
        if not q_terms:
            return "Query vuota o troppo generica."

        n_docs = len(self._chunks)
        scored: list[tuple[float, DocChunk]] = []
        for chunk in self._chunks:
            score = 0.0
            for term in q_terms:
                f = chunk.tf.get(term, 0)
                if f == 0:
                    continue
                df = self._df[term]
                idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
                denom = f + k1 * (1.0 - b + b * (chunk.length / self._avgdl))
                score += idf * ((f * (k1 + 1.0)) / denom)
            if score > 0.0:
                scored.append((score, chunk))

        if not scored:
            return f"Nessun passaggio trovato nei documenti locali per: {query}"

        scored.sort(key=lambda x: x[0], reverse=True)
        parts: list[str] = []
        total_chars = 0
        for _score, ch in scored[:top_k]:
            header = f"[{ch.source} § {ch.heading}]" if ch.heading else f"[{ch.source}]"
            snippet = re.sub(r"\s+", " ", ch.text).strip()[:360]
            entry = f"{header} {snippet}"
            if total_chars + len(entry) > 1150 and parts:
                break
            parts.append(entry)
            total_chars += len(entry)
        return "\n".join(parts)
