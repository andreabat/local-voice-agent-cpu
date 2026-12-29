"""Client leggero MCP (Model Context Protocol) su stdio (JSON-RPC 2.0, zero dipendenze esterne)."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class MCPToolSpec:
    server_name: str
    remote_name: str
    exposed_name: str
    description: str
    input_schema: dict[str, Any]


class MCPStdioClient:
    """Gestisce un singolo server MCP avviato come sottoprocesso stdio (newline-delimited JSON-RPC 2.0)."""

    def __init__(
        self,
        name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout_s: float = 15.0,
    ) -> None:
        self.name = name
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._next_id = 1

        proc_env = os.environ.copy()
        if env:
            proc_env.update({str(k): str(v) for k, v in env.items()})

        self._proc = subprocess.Popen(
            [command, *(args or [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=proc_env,
        )
        self._initialize()

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                msg["params"] = params
            self._send(msg)

            assert self._proc.stdout is not None
            while True:
                line = self._proc.stdout.readline()
                if not line:
                    err = ""
                    if self._proc.stderr is not None:
                        try:
                            err = self._proc.stderr.read()
                        except Exception:
                            pass
                    raise RuntimeError(f"Server MCP '{self.name}' terminato inaspettatamente. {err}".strip())
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # Ignora notifiche asincrone senza 'id'
                if data.get("id") != req_id:
                    continue
                if "error" in data and data["error"] is not None:
                    raise RuntimeError(f"Errore MCP '{self.name}' ({method}): {data['error']}")
                return data.get("result") or {}

    def _initialize(self) -> None:
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "local-voice-agent-cpu", "version": "1.0.0"},
            },
        )
        with self._lock:
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def list_tools(self) -> list[dict[str, Any]]:
        res = self._request("tools/list", {})
        return list(res.get("tools") or [])

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        res = self._request("tools/call", {"name": tool_name, "arguments": arguments})
        content = res.get("content") or []
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        text = "\n".join(p for p in parts if p).strip()
        if not text:
            text = json.dumps(res, ensure_ascii=False)
        return text[:1200]

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass


class MCPToolRegistry:
    """Carica uno o più server MCP da mcp_servers.json e li espone come tool per Ollama."""

    def __init__(self, config_path: Path) -> None:
        self.config_path = config_path
        self._clients: dict[str, MCPStdioClient] = {}
        self._tools: dict[str, MCPToolSpec] = {}
        self._load_config(config_path)

    def _load_config(self, config_path: Path) -> None:
        if not config_path.is_file():
            raise FileNotFoundError(f"File configurazione MCP non trovato: {config_path}")
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        servers = raw.get("mcpServers") or raw.get("servers") or {}
        for server_name, spec in servers.items():
            if not isinstance(spec, dict) or spec.get("disabled"):
                continue
            command = spec.get("command")
            if not command:
                continue
            try:
                client = MCPStdioClient(
                    name=server_name,
                    command=str(command),
                    args=[str(a) for a in spec.get("args", [])],
                    env=spec.get("env"),
                )
                tools = client.list_tools()
                self._clients[server_name] = client
                for t in tools:
                    remote_name = str(t.get("name", "")).strip()
                    if not remote_name:
                        continue
                    exposed = f"mcp_{server_name}__{remote_name}"
                    schema = t.get("inputSchema") or {"type": "object", "properties": {}, "required": []}
                    self._tools[exposed] = MCPToolSpec(
                        server_name=server_name,
                        remote_name=remote_name,
                        exposed_name=exposed,
                        description=str(t.get("description") or f"MCP tool {remote_name} ({server_name})"),
                        input_schema=schema,
                    )
                print(f"  [MCP] Server '{server_name}' connesso ({len(tools)} tool)")
            except Exception as exc:
                print(f"  [MCP] Avviso: impossibile avviare server '{server_name}': {exc}")

    @property
    def tool_count(self) -> int:
        return len(self._tools)

    def ollama_schemas(self) -> list[dict[str, Any]]:
        schemas: list[dict[str, Any]] = []
        for spec in self._tools.values():
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": spec.exposed_name,
                        "description": spec.description,
                        "parameters": spec.input_schema,
                    },
                }
            )
        return schemas

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        spec = self._tools[name]
        client = self._clients[spec.server_name]
        return client.call_tool(spec.remote_name, arguments)

    def close(self) -> None:
        for client in self._clients.values():
            client.close()
        self._clients.clear()
        self._tools.clear()
