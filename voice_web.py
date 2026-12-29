"""Avvia l'interfaccia Web locale stile Voice Mode (FastAPI + WebSocket)."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from voice_agent.web_server import WebAgentConfig, create_app


def main() -> None:
    p = argparse.ArgumentParser(description="Voice Mode Web UI locale (100% CPU)")
    p.add_argument("--host", default="127.0.0.1", help="Host bind (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8080, help="Porta HTTP (default: 8080)")
    p.add_argument("--model", default="qwen3:8b", help="Modello Ollama (default: qwen3:8b)")
    p.add_argument("--ollama-url", default="http://localhost:11434", help="URL Ollama")
    p.add_argument("--asr", choices=["tinyasr", "parakeet"], default="tinyasr", help="Motore ASR (default: tinyasr)")
    p.add_argument("--tts", choices=["neutts", "kokoro"], default="neutts", help="Motore TTS (default: neutts)")
    p.add_argument("--speaker", default="giulia", help="Voce di default (es. giulia, marco)")
    p.add_argument("--voice-file", type=Path, default=None, help="File voce personalizzato (.mtv)")
    p.add_argument("--voice-transcript", default=None, help="Trascrizione voce (opzionale se esiste .json)")
    p.add_argument("--no-turn-detector", action="store_true", help="Usa solo EOU nativo / VAD")
    p.add_argument("--no-tools", action="store_true", help="Disabilita tool locali")
    args = p.parse_args()

    cfg = WebAgentConfig(
        model=args.model,
        ollama_url=args.ollama_url,
        asr_engine=args.asr,
        tts_engine=args.tts,
        speaker=args.speaker,
        voice_file=args.voice_file,
        voice_transcript=args.voice_transcript,
        use_turn_detector=not args.no_turn_detector,
        enable_tools=not args.no_tools,
    )
    app = create_app(cfg)
    print(f"\nApri nel browser: http://{args.host}:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
