#!/usr/bin/env python3
"""Server MCP stdio leggero (JSON-RPC 2.0, zero dipendenze esterne) per Luxir Search Engine.

Connette l'agente vocale locale a un'istanza Luxir (https://luxir.org, default http://localhost:9400)
tramite le API HTTP JSON/NDJSON ufficiali:
  - GET  /collections/{collection}/_search
  - POST /collections/{collection}/_update (application/x-ndjson)

Variabili d'ambiente opzionali:
  - LUXIR_URL        (default: http://localhost:9400)
  - LUXIR_COLLECTION (default: notes)
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

LUXIR_URL = os.environ.get("LUXIR_URL", "http://localhost:9400").rstrip("/")
DEFAULT_COLLECTION = os.environ.get("LUXIR_COLLECTION", "notes")
SUPPORTED_EXTS = {".md", ".txt", ".rst", ".json", ".yaml", ".yml", ".toml", ".csv"}
IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", "output", "dist", "build"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "search",
        "description": (
            "Cerca documenti, appunti o memoria a lungo termine indicizzati in Luxir (motore C++ ultra-veloce). "
            "Restituisce i passaggi più rilevanti."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Domanda o parole chiave da cercare"},
                "collection": {
                    "type": "string",
                    "description": f"Nome collezione Luxir (default: {DEFAULT_COLLECTION})",
                },
                "limit": {"type": "integer", "description": "Numero massimo di risultati (default: 4)"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "index_doc",
        "description": "Indicizza o aggiorna un singolo documento o promemoria nella collezione Luxir.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Titolo del documento"},
                "body": {"type": "string", "description": "Contenuto testuale da indicizzare"},
                "doc_id": {"type": "string", "description": "ID opzionale (generato automaticamente se omesso)"},
                "collection": {
                    "type": "string",
                    "description": f"Nome collezione Luxir (default: {DEFAULT_COLLECTION})",
                },
            },
            "required": ["title", "body"],
        },
    },
    {
        "name": "index_folder",
        "description": "Indicizza in batch una cartella locale di file .md/.txt in una collezione Luxir (NDJSON).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "folder_path": {"type": "string", "description": "Percorso della cartella locale da indicizzare"},
                "collection": {
                    "type": "string",
                    "description": f"Nome collezione Luxir (default: {DEFAULT_COLLECTION})",
                },
            },
            "required": ["folder_path"],
        },
    },
]


def _parse_ndjson_or_json(raw: str) -> list[dict[str, Any]]:
    raw = raw.strip()
    if not raw:
        return []
    out: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                out.append(item)
        except json.JSONDecodeError:
            continue
    return out


def _http_request(
    method: str,
    path: str,
    body: bytes | None = None,
    content_type: str = "application/json",
    timeout: float = 10.0,
) -> str:
    url = f"{LUXIR_URL}{path}"
    headers = {"Accept": "application/x-ndjson, application/json"}
    if body is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"Luxir HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"Impossibile raggiungere Luxir su {LUXIR_URL} ({exc.reason}). Avvia Luxir prima di usarlo."
        ) from exc


def _extract_docs(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Estrae i documenti da una risposta NDJSON o JSON di Luxir /_search."""
    docs: list[dict[str, Any]] = []
    for rec in records:
        if isinstance(rec.get("docs"), list):
            docs.extend(d for d in rec["docs"] if isinstance(d, dict))
        elif isinstance(rec.get("hits"), list):
            docs.extend(d for d in rec["hits"] if isinstance(d, dict))
        elif isinstance(rec.get("doc"), dict):
            docs.append(rec["doc"])
        elif any(k in rec for k in ("id", "title_t", "body_t", "title", "body", "text")):
            docs.append(rec)
    return docs


def _tool_search(args: dict[str, Any]) -> str:
    query = str(args.get("query", "")).strip()
    if not query:
        return "Query vuota."
    collection = urllib.parse.quote(str(args.get("collection") or DEFAULT_COLLECTION), safe="")
    limit = max(1, min(10, int(args.get("limit", 4))))
    qs = urllib.parse.urlencode({"q": query, "limit": str(limit)})
    raw = _http_request("GET", f"/collections/{collection}/_search?{qs}")
    docs = _extract_docs(_parse_ndjson_or_json(raw))
    if not docs:
        return f"Nessun risultato in Luxir ({collection}) per: {query}"

    lines: list[str] = []
    for doc in docs[:limit]:
        title = str(doc.get("title_t") or doc.get("title") or doc.get("source_s") or doc.get("id") or "doc")
        body = str(doc.get("body_t") or doc.get("body") or doc.get("text") or "").strip()
        snippet = " ".join(body.split())[:300]
        lines.append(f"[{title}] {snippet}" if snippet else f"[{title}]")
    return "\n".join(lines)[:1150]


def _tool_index_doc(args: dict[str, Any]) -> str:
    title = str(args.get("title", "")).strip()
    body = str(args.get("body", "")).strip()
    if not title or not body:
        return "Servono sia 'title' sia 'body'."
    collection = urllib.parse.quote(str(args.get("collection") or DEFAULT_COLLECTION), safe="")
    doc_id = str(args.get("doc_id") or hashlib.sha1(f"{title}:{body[:120]}".encode()).hexdigest()[:16])
    payload = (
        json.dumps({"id": doc_id, "title_t": title, "body_t": body}, ensure_ascii=False)
        + "\n"
        + json.dumps({"_end_": {"commit": {}}})
        + "\n"
    ).encode("utf-8")
    _http_request("POST", f"/collections/{collection}/_update", body=payload, content_type="application/x-ndjson")
    return f"Documento '{title}' (id={doc_id}) indicizzato in Luxir/{collection}."


def _tool_index_folder(args: dict[str, Any]) -> str:
    root = Path(str(args.get("folder_path", ""))).expanduser().resolve()
    if not root.is_dir():
        return f"Cartella non trovata: {root}"
    collection = urllib.parse.quote(str(args.get("collection") or DEFAULT_COLLECTION), safe="")
    ndjson_lines: list[str] = []
    count = 0
    for path in sorted(root.rglob("*")):
        rel_parts = path.relative_to(root).parts
        if any(p in IGNORED_DIRS or p.startswith(".") for p in rel_parts):
            continue
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTS or path.stat().st_size > 2_000_000:
            continue
        content = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not content:
            continue
        rel = str(path.relative_to(root))
        doc_id = hashlib.sha1(rel.encode()).hexdigest()[:16]
        ndjson_lines.append(
            json.dumps({"id": doc_id, "title_t": rel, "body_t": content[:20_000]}, ensure_ascii=False)
        )
        count += 1

    if count == 0:
        return f"Nessun file supportato trovato in {root}."
    ndjson_lines.append(json.dumps({"_end_": {"commit": {}}}))
    payload = ("\n".join(ndjson_lines) + "\n").encode("utf-8")
    _http_request(
        "POST",
        f"/collections/{collection}/_update",
        body=payload,
        content_type="application/x-ndjson",
        timeout=30.0,
    )
    return f"Indicizzati {count} file da {root} nella collezione Luxir/{collection}."


def _handle_tool_call(name: str, arguments: dict[str, Any]) -> str:
    if name == "search":
        return _tool_search(arguments)
    if name == "index_doc":
        return _tool_index_doc(arguments)
    if name == "index_folder":
        return _tool_index_folder(arguments)
    raise ValueError(f"Tool sconosciuto: {name}")


def main() -> None:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        mid = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}

        if method == "notifications/initialized":
            continue

        try:
            if method == "initialize":
                result: dict[str, Any] = {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "luxir-mcp", "version": "0.1.0"},
                }
            elif method == "tools/list":
                result = {"tools": TOOLS}
            elif method == "tools/call":
                text = _handle_tool_call(str(params.get("name", "")), params.get("arguments") or {})
                result = {"content": [{"type": "text", "text": text}]}
            else:
                if mid is not None:
                    print(
                        json.dumps({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"Method not found: {method}"}}),
                        flush=True,
                    )
                continue

            if mid is not None:
                print(json.dumps({"jsonrpc": "2.0", "id": mid, "result": result}, ensure_ascii=False), flush=True)
        except Exception as exc:
            if mid is not None:
                print(
                    json.dumps({"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": f"Errore Luxir: {exc}"}], "isError": True}}, ensure_ascii=False),
                    flush=True,
                )


if __name__ == "__main__":
    main()
