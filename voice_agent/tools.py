"""Tool locali leggeri per l'agente vocale (data/ora, meteo, Wikipedia IT, timer, note)."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

from .mcp_client import MCPToolRegistry
from .rag import LocalDocIndex

NOTES_PATH = Path("output/notes.json")

_DAYS_IT = ["lunedì", "martedì", "mercoledì", "giovedì", "venerdì", "sabato", "domenica"]
_MONTHS_IT = [
    "",
    "gennaio",
    "febbraio",
    "marzo",
    "aprile",
    "maggio",
    "giugno",
    "luglio",
    "agosto",
    "settembre",
    "ottobre",
    "novembre",
    "dicembre",
]

_WMO_IT = {
    0: "cielo sereno",
    1: "prevalentemente sereno",
    2: "parzialmente nuvoloso",
    3: "coperto",
    45: "nebbia",
    48: "nebbia con brina",
    51: "pioggerella leggera",
    53: "pioggerella moderata",
    55: "pioggerella intensa",
    61: "pioggia leggera",
    63: "pioggia moderata",
    65: "pioggia forte",
    71: "neve leggera",
    73: "neve moderata",
    75: "neve intensa",
    80: "rovesci leggeri",
    81: "rovesci moderati",
    82: "rovesci forti",
    95: "temporale",
}

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": "Restituisce la data, il giorno della settimana e l'ora locale attuali.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Recupera il meteo attuale (temperatura, condizioni e vento) per una città.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "Nome della città, es. Milano, Roma, Bologna"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Imposta un timer che avvisa l'utente a voce allo scadere del tempo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "seconds": {"type": "integer", "description": "Durata del timer in secondi"},
                    "label": {"type": "string", "description": "Motivo del timer, es. pasta, caffè, pausa"},
                },
                "required": ["seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_note",
            "description": "Salva una nota o un promemoria vocale in locale.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Testo della nota da salvare"}
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_notes",
            "description": "Legge le note e i promemoria salvati in locale.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_wikipedia",
            "description": "Cerca un breve riassunto aggiornato su Wikipedia in italiano per un argomento, persona o luogo.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Argomento da cercare su Wikipedia"}
                },
                "required": ["topic"],
            },
        },
    },
]


class LocalToolbox:
    """Esegue i tool locali richiesti dall'LLM."""

    def __init__(
        self,
        on_timer_fire: Callable[[str], None] | None = None,
        mcp_config: Path | None = None,
        docs_dir: Path | None = None,
    ) -> None:
        self._on_timer_fire = on_timer_fire
        self._http = httpx.Client(timeout=8.0, headers={"User-Agent": "NeuTTS-VoiceAgent/1.0"})
        self._timers: list[threading.Timer] = []
        self._mcp: MCPToolRegistry | None = MCPToolRegistry(mcp_config) if mcp_config is not None else None
        self._rag: LocalDocIndex | None = None
        if docs_dir is not None:
            self._rag = LocalDocIndex(docs_dir)
            print(
                f"  [RAG] Indicizzati {self._rag.chunk_count} chunk da "
                f"{self._rag.file_count} file in {docs_dir}"
            )

    def ollama_schemas(self) -> list[dict[str, Any]]:
        schemas = list(TOOLS_SCHEMA)
        if self._rag is not None:
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": "search_docs",
                        "description": (
                            "Cerca nei documenti, appunti e file locali caricati dall'utente (RAG BM25). "
                            "Usa questo tool quando l'utente fa domande sui propri file, appunti, manuali o documentazione."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {
                                    "type": "string",
                                    "description": "Parole chiave o domanda da cercare nei documenti locali",
                                }
                            },
                            "required": ["query"],
                        },
                    },
                }
            )
        if self._mcp is not None:
            schemas.extend(self._mcp.ollama_schemas())
        return schemas

    def close(self) -> None:
        for t in self._timers:
            t.cancel()
        self._timers.clear()
        if self._mcp is not None:
            self._mcp.close()
        self._http.close()

    def execute(self, name: str, arguments: dict[str, Any] | str) -> str:
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError:
                arguments = {}

        try:
            if name == "get_current_datetime":
                return self._get_current_datetime()
            if name == "get_weather":
                return self._get_weather(str(arguments.get("city", "")))
            if name == "set_timer":
                return self._set_timer(int(arguments.get("seconds", 0)), str(arguments.get("label", "timer")))
            if name == "save_note":
                return self._save_note(str(arguments.get("text", "")))
            if name == "list_notes":
                return self._list_notes()
            if name == "search_wikipedia":
                return self._search_wikipedia(str(arguments.get("topic", "")))
            if name == "search_docs" and self._rag is not None:
                return self._rag.search(str(arguments.get("query", "")))
            if self._mcp is not None and self._mcp.has_tool(name):
                return self._mcp.execute(name, arguments)
            return f"Tool sconosciuto: {name}"
        except Exception as exc:
            return f"Errore durante l'esecuzione del tool {name}: {exc}"

    def _get_current_datetime(self) -> str:
        now = datetime.now()
        day = _DAYS_IT[now.weekday()]
        month = _MONTHS_IT[now.month]
        return f"Oggi è {day} {now.day} {month} {now.year}, sono le {now.strftime('%H:%M')}."

    def _get_weather(self, city: str) -> str:
        if not city.strip():
            return "Specifica una città."
        geo = self._http.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "it", "format": "json"},
        ).json()
        results = geo.get("results") or []
        if not results:
            return f"Non ho trovato la città {city}."
        loc = results[0]
        weather = self._http.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                "timezone": "auto",
            },
        ).json()
        cur = weather.get("current", {})
        cond = _WMO_IT.get(int(cur.get("weather_code", -1)), "condizioni variabili")
        return (
            f"Meteo a {loc['name']}: {cond}, temperatura {cur.get('temperature_2m')} gradi "
            f"(percepiti {cur.get('apparent_temperature')} gradi), vento {cur.get('wind_speed_10m')} km/h."
        )

    def _set_timer(self, seconds: int, label: str) -> str:
        if seconds <= 0:
            return "La durata del timer deve essere maggiore di zero secondi."
        clean_label = label.strip() or "promemoria"

        def _fire() -> None:
            msg = f"Attenzione! È scaduto il timer per {clean_label}!"
            if self._on_timer_fire is not None:
                self._on_timer_fire(msg)
            else:
                print(f"\n[Timer] {msg}")

        timer = threading.Timer(seconds, _fire)
        timer.daemon = True
        timer.start()
        self._timers.append(timer)
        return f"Timer impostato per {seconds} secondi ({clean_label})."

    def _save_note(self, text: str) -> str:
        text = text.strip()
        if not text:
            return "Nota vuota, non salvata."
        NOTES_PATH.parent.mkdir(parents=True, exist_ok=True)
        notes = json.loads(NOTES_PATH.read_text(encoding="utf-8")) if NOTES_PATH.is_file() else []
        notes.append({"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "text": text})
        NOTES_PATH.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
        return f"Nota salvata ({len(notes)} note totali)."

    def _list_notes(self) -> str:
        if not NOTES_PATH.is_file():
            return "Non ci sono note salvate."
        notes = json.loads(NOTES_PATH.read_text(encoding="utf-8"))
        if not notes:
            return "Non ci sono note salvate."
        recent = notes[-5:]
        return "Ultime note salvate: " + " | ".join(f"{n['text']} ({n['time']})" for n in recent)

    def _search_wikipedia(self, topic: str) -> str:
        topic = topic.strip()
        if not topic:
            return "Argomento vuoto."
        search = self._http.get(
            "https://it.wikipedia.org/w/api.php",
            params={"action": "opensearch", "search": topic, "limit": 1, "format": "json"},
        ).json()
        titles = search[1] if len(search) > 1 else []
        if not titles:
            return f"Nessun risultato su Wikipedia per {topic}."
        title = titles[0]
        summary = self._http.get(
            f"https://it.wikipedia.org/api/rest_v1/page/summary/{title.replace(' ', '_')}"
        ).json()
        extract = summary.get("extract", "").strip()
        return extract[:500] if extract else f"Trovata la pagina {title}, ma senza riassunto."
