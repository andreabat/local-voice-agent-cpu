"""Client streaming per Ollama con supporto tool calling e keep_alive per conversazione vocale."""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable, Generator
from typing import Any, Protocol

import httpx

from .language import system_prompt_for_language
from .tools import LocalToolbox


class LLMClient(Protocol):
    model: str
    base_url: str

    def warmup(self) -> None: ...
    def list_models(self) -> list[str]: ...
    def stream_sentences(
        self,
        history: list[dict[str, Any]],
        cancel_event: threading.Event | None = None,
        tool_trace_out: list[dict[str, Any]] | None = None,
        on_tool_event: Callable[[str, dict[str, Any], str], None] | None = None,
        language: str | None = None,
    ) -> Generator[str, None, None]: ...
    def close(self) -> None: ...

DEFAULT_SYSTEM_PROMPT = (
    "Sei un assistente vocale italiano caldo, empatico, brillante e spontaneo. "
    "Quando l'utente chiede ora, data, meteo, un timer, di salvare o leggere note, oppure informazioni factuali, "
    "DEVI prima invocare il tool appropriato ogni singola volta (anche se l'hai già fatto nel turno precedente: senza chiamare il tool l'azione NON viene eseguita). "
    "Quando invece rispondi a voce all'utente, usa 1-3 frasi brevi e scorrevoli in italiano parlato naturale, "
    "con tono vivo e punteggiatura espressiva, senza elenchi puntati, markdown né emoji."
)

# Divide su fine frase (. ? ! ; :) seguito da spazio o fine riga, evitando numeri decimali (es. 1.5)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;:])(?=\s+)")
# Per il primissimo chunk del turno consente di iniziare a parlare anche su una virgola
_FIRST_CHUNK_SPLIT_RE = re.compile(r"(?<=[.!?;:,])(?=\s+)")
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_FIRST_CHUNK_MIN_CHARS = 18
_MIN_CHUNK_CHARS = 28  # Evita micro-frammenti da 1-2 parole che spezzano la prosodia del TTS


def _clean_for_tts(text: str) -> str:
    text = _THINK_TAG_RE.sub("", text)
    text = text.replace("*", "").replace("#", "").replace("`", "").replace("_", " ")
    text = "".join(
        ch
        for ch in text
        if ch.isalnum()
        or ch.isspace()
        or ch in ".,!?;:'\"-()àèéìòùÀÈÉÌÒÙáíóúÁÍÓÚñÑçÇãõÃÕâêôÂÊÔüÜ¿¡"
    )
    return re.sub(r"\s+", " ", text).strip()


def _has_speakable_text(text: str) -> bool:
    return any(ch.isalnum() for ch in text)


class OllamaChat:
    """Gestisce la conversazione con Ollama in streaming, con tool calling e pre-warm."""

    def __init__(
        self,
        model: str = "qwen3:8b",
        base_url: str = "http://localhost:11434",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        toolbox: LocalToolbox | None = None,
        keep_alive: str = "15m",
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.system_prompt = system_prompt
        self.toolbox = toolbox
        self.keep_alive = keep_alive
        self._client = httpx.Client(timeout=httpx.Timeout(60.0, connect=5.0))

    def close(self) -> None:
        self._client.close()

    def list_models(self) -> list[str]:
        try:
            r = self._client.get(f"{self.base_url}/api/tags", timeout=2.0)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", []) if "embed" not in m["name"]]
            if self.model not in models:
                models.insert(0, self.model)
            return models
        except Exception:
            return [self.model]

    def warmup(self) -> None:
        """Pre-carica il modello in RAM su Ollama per evitare cold-start alla prima domanda."""
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": "ciao"}],
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": {"num_predict": 1},
        }
        resp = self._client.post(f"{self.base_url}/api/chat", json=payload)
        resp.raise_for_status()

    def stream_sentences(
        self,
        history: list[dict[str, Any]],
        cancel_event: threading.Event | None = None,
        tool_trace_out: list[dict[str, Any]] | None = None,
        on_tool_event: Callable[[str, dict[str, Any], str], None] | None = None,
        language: str | None = None,
    ) -> Generator[str, None, None]:
        """Streamma i token da Ollama (eseguendo eventuali tool call) e fa yield di ogni frase completa.

        Se `tool_trace_out` è passato, vi accumula i messaggi `assistant(tool_calls)` e `tool`
        così il chiamante può conservarli nella cronologia (evitando che l'LLM smetta di chiamare
        i tool nei turni successivi per in-context imitation).
        """
        sys_prompt = (
            system_prompt_for_language(language, base_prompt=self.system_prompt)
            if language
            else self.system_prompt
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            *history,
        ]

        # Massimo 3 iterazioni di tool calling per turno
        for step in range(3):
            if cancel_event is not None and cancel_event.is_set():
                return

            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "stream": True,
                "think": False,
                "keep_alive": self.keep_alive,
                "options": {
                    # Temperatura più bassa al passo 0 per rendere il tool calling più deterministico
                    "temperature": 0.25 if (self.toolbox is not None and step == 0) else 0.55,
                    "num_predict": 180,
                },
            }
            if self.toolbox is not None:
                payload["tools"] = self.toolbox.ollama_schemas()

            buffer = ""
            pending_short = ""
            in_think = False
            first_emitted = False
            collected_tool_calls: list[dict[str, Any]] = []

            with self._client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if not line:
                        continue
                    chunk = json.loads(line)
                    msg = chunk.get("message", {})

                    if msg.get("tool_calls"):
                        collected_tool_calls.extend(msg["tool_calls"])

                    token = msg.get("content", "")
                    if token:
                        if "<think>" in token:
                            in_think = True
                            token = token.split("<think>", 1)[0]
                        if in_think:
                            if "</think>" in token:
                                in_think = False
                                token = token.split("</think>", 1)[1]
                            else:
                                continue

                        buffer += token
                        splitter = _FIRST_CHUNK_SPLIT_RE if not first_emitted else _SENTENCE_SPLIT_RE
                        parts = splitter.split(buffer)
                        if len(parts) > 1:
                            for sentence in parts[:-1]:
                                cleaned = _clean_for_tts(sentence)
                                if not _has_speakable_text(cleaned):
                                    continue
                                combined = (
                                    f"{pending_short} {cleaned}".strip() if pending_short else cleaned
                                )
                                min_chars = _FIRST_CHUNK_MIN_CHARS if not first_emitted else _MIN_CHUNK_CHARS
                                if len(combined) < min_chars:
                                    pending_short = combined
                                else:
                                    pending_short = ""
                                    first_emitted = True
                                    yield combined
                            buffer = parts[-1]

                    if chunk.get("done"):
                        break

            tail = _clean_for_tts(f"{pending_short} {buffer}".strip())
            if _has_speakable_text(tail) and (cancel_event is None or not cancel_event.is_set()):
                yield tail

            if not collected_tool_calls or self.toolbox is None:
                return

            # Esegue i tool richiesti dall'LLM e passa i risultati al giro successivo
            assistant_call_msg = {"role": "assistant", "content": "", "tool_calls": collected_tool_calls}
            messages.append(assistant_call_msg)
            if tool_trace_out is not None:
                tool_trace_out.append(assistant_call_msg)
            for call in collected_tool_calls:
                fn = call.get("function", {})
                fn_name = fn.get("name", "")
                fn_args = fn.get("arguments", {})
                print(f"\n  [Tool -> {fn_name}({fn_args})]", flush=True)
                result = self.toolbox.execute(fn_name, fn_args)
                print(f"  [Tool <- {result}]", flush=True)
                if on_tool_event is not None:
                    on_tool_event(fn_name, fn_args if isinstance(fn_args, dict) else {}, result)
                tool_msg = {"role": "tool", "content": result}
                messages.append(tool_msg)
                if tool_trace_out is not None:
                    tool_trace_out.append(tool_msg)


class OpenAICompatibleChat:
    """Client streaming OpenAI-compatible (`/v1/chat/completions`) per llama-server, LM Studio, vLLM, MLX, ecc."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8080/v1",
        api_key: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        toolbox: LocalToolbox | None = None,
    ) -> None:
        self.model = model
        clean_base = base_url.rstrip("/")
        self.base_url = clean_base if clean_base.endswith("/v1") else f"{clean_base}/v1"
        self.system_prompt = system_prompt
        self.toolbox = toolbox
        key = api_key or os.environ.get("OPENAI_API_KEY") or "local-no-key"
        self._client = httpx.Client(
            timeout=httpx.Timeout(60.0, connect=5.0),
            headers={"Authorization": f"Bearer {key}"},
        )

    def close(self) -> None:
        self._client.close()

    def list_models(self) -> list[str]:
        try:
            r = self._client.get(f"{self.base_url}/models", timeout=2.0)
            r.raise_for_status()
            models = [str(m.get("id")) for m in r.json().get("data", []) if m.get("id")]
            if self.model not in models:
                models.insert(0, self.model)
            return models
        except Exception:
            return [self.model]

    def warmup(self) -> None:
        try:
            self._client.get(f"{self.base_url}/models", timeout=3.0)
        except Exception:
            pass

    def stream_sentences(
        self,
        history: list[dict[str, Any]],
        cancel_event: threading.Event | None = None,
        tool_trace_out: list[dict[str, Any]] | None = None,
        on_tool_event: Callable[[str, dict[str, Any], str], None] | None = None,
        language: str | None = None,
    ) -> Generator[str, None, None]:
        sys_prompt = (
            system_prompt_for_language(language, base_prompt=self.system_prompt)
            if language
            else self.system_prompt
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            *history,
        ]

        for step in range(3):
            if cancel_event is not None and cancel_event.is_set():
                return

            payload: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "stream": True,
                "temperature": 0.25 if (self.toolbox is not None and step == 0) else 0.55,
                "max_tokens": 512,
            }
            if self.toolbox is not None:
                payload["tools"] = self.toolbox.ollama_schemas()

            buffer = ""
            pending_short = ""
            in_think = False
            first_emitted = False
            tc_acc: dict[int, dict[str, Any]] = {}

            with self._client.stream("POST", f"{self.base_url}/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if not line or not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if raw == "[DONE]":
                        break
                    chunk = json.loads(raw)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}

                    for tc in delta.get("tool_calls") or []:
                        idx = int(tc.get("index", 0))
                        entry = tc_acc.setdefault(
                            idx,
                            {
                                "id": tc.get("id") or f"call_{step}_{idx}",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            },
                        )
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

                    token = delta.get("content") or ""
                    if token:
                        if "<think>" in token:
                            in_think = True
                            token = token.split("<think>", 1)[0]
                        if in_think:
                            if "</think>" in token:
                                in_think = False
                                token = token.split("</think>", 1)[1]
                            else:
                                continue

                        buffer += token
                        splitter = _FIRST_CHUNK_SPLIT_RE if not first_emitted else _SENTENCE_SPLIT_RE
                        parts = splitter.split(buffer)
                        if len(parts) > 1:
                            for sentence in parts[:-1]:
                                cleaned = _clean_for_tts(sentence)
                                if not _has_speakable_text(cleaned):
                                    continue
                                combined = (
                                    f"{pending_short} {cleaned}".strip() if pending_short else cleaned
                                )
                                min_chars = _FIRST_CHUNK_MIN_CHARS if not first_emitted else _MIN_CHUNK_CHARS
                                if len(combined) < min_chars:
                                    pending_short = combined
                                else:
                                    pending_short = ""
                                    first_emitted = True
                                    yield combined
                            buffer = parts[-1]

            tail = _clean_for_tts(f"{pending_short} {buffer}".strip())
            if _has_speakable_text(tail) and (cancel_event is None or not cancel_event.is_set()):
                yield tail

            collected_tool_calls = [tc_acc[i] for i in sorted(tc_acc)]
            if not collected_tool_calls or self.toolbox is None:
                return

            assistant_call_msg = {"role": "assistant", "content": "", "tool_calls": collected_tool_calls}
            messages.append(assistant_call_msg)
            if tool_trace_out is not None:
                tool_trace_out.append(assistant_call_msg)
            for call in collected_tool_calls:
                fn = call.get("function", {})
                fn_name = fn.get("name", "")
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    parsed_args = {}
                print(f"\n  [Tool -> {fn_name}({parsed_args})]", flush=True)
                result = self.toolbox.execute(fn_name, parsed_args)
                print(f"  [Tool <- {result}]", flush=True)
                if on_tool_event is not None:
                    on_tool_event(fn_name, parsed_args if isinstance(parsed_args, dict) else {}, result)
                tool_msg = {"role": "tool", "tool_call_id": call.get("id", ""), "content": result}
                messages.append(tool_msg)
                if tool_trace_out is not None:
                    tool_trace_out.append(tool_msg)


def create_llm_client(
    api: str = "ollama",
    model: str = "qwen3:8b",
    base_url: str = "http://localhost:11434",
    api_key: str | None = None,
    toolbox: LocalToolbox | None = None,
) -> LLMClient:
    """Factory per creare il client LLM (Ollama nativo oppure OpenAI-compatible)."""
    if api == "openai":
        return OpenAICompatibleChat(
            model=model,
            base_url=base_url,
            api_key=api_key,
            toolbox=toolbox,
        )
    return OllamaChat(model=model, base_url=base_url, toolbox=toolbox)
