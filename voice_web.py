"""Avvia l'interfaccia Web locale stile Voice Mode (FastAPI + WebSocket, opzionale HTTPS + QR)."""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
from pathlib import Path

import segno
import uvicorn

from voice_agent.web_server import WebAgentConfig, create_app

CERT_CACHE_DIR = Path.home() / ".cache" / "local-voice-agent" / "certs"


def _detect_lan_ip() -> str:
    """Rileva l'IP locale LAN senza inviare traffico di rete."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _find_available_port(host: str, preferred_port: int, max_tries: int = 20) -> int:
    """Verifica se `preferred_port` è libera su `host`; altrimenti cerca la prima porta libera."""
    for port in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _ensure_local_tls_cert(lan_ip: str) -> tuple[Path, Path]:
    """Genera (o riusa) un certificato TLS locale con SAN per localhost + IP LAN."""
    CERT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe_ip = lan_ip.replace(":", "_")
    cert_path = CERT_CACHE_DIR / f"voice-{safe_ip}.crt"
    key_path = CERT_CACHE_DIR / f"voice-{safe_ip}.key"
    if cert_path.is_file() and key_path.is_file():
        return cert_path, key_path

    if shutil.which("mkcert"):
        subprocess.run(
            [
                "mkcert",
                "-cert-file",
                str(cert_path),
                "-key-file",
                str(key_path),
                "localhost",
                "127.0.0.1",
                lan_ip,
            ],
            check=True,
        )
        return cert_path, key_path

    if not shutil.which("openssl"):
        raise RuntimeError("Serve 'openssl' (o 'mkcert') per generare il certificato TLS locale (--https).")

    san = f"DNS:localhost,IP:127.0.0.1,IP:{lan_ip}"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-sha256",
            "-days",
            "365",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-subj",
            "/CN=Local Voice Agent",
            "-addext",
            f"subjectAltName={san}",
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return cert_path, key_path


def main() -> None:
    p = argparse.ArgumentParser(description="Voice Mode Web UI locale (100% CPU)")
    p.add_argument("--host", default=None, help="Host bind (default: 127.0.0.1, oppure 0.0.0.0 con --https)")
    p.add_argument("--port", type=int, default=8080, help="Porta HTTP/HTTPS (default: 8080)")
    p.add_argument("--https", action="store_true", help="Abilita HTTPS locale + QR code per accesso da smartphone in LAN/Tailscale")
    p.add_argument("--ssl-certfile", type=Path, default=None, help="Percorso certificato TLS personalizzato (.crt/.pem)")
    p.add_argument("--ssl-keyfile", type=Path, default=None, help="Percorso chiave privata TLS personalizzata (.key)")
    p.add_argument("--model", default="qwen3:8b", help="Modello LLM (default: qwen3:8b)")
    p.add_argument("--llm-api", choices=["ollama", "openai"], default="ollama", help="Protocollo LLM: ollama (default) o openai (/v1/chat/completions per llama-server, LM Studio, vLLM, MLX)")
    p.add_argument("--ollama-url", "--api-base", dest="ollama_url", default="http://localhost:11434", help="URL base LLM (Ollama o OpenAI-compatible)")
    p.add_argument("--api-key", default=None, help="API key opzionale per endpoint OpenAI-compatible (oppure env OPENAI_API_KEY)")
    p.add_argument("--asr", choices=["tinyasr", "parakeet"], default="tinyasr", help="Motore ASR (default: tinyasr)")
    p.add_argument("--tts", choices=["neutts", "kokoro"], default="neutts", help="Motore TTS (default: neutts)")
    p.add_argument("--speaker", default="giulia", help="Voce di default (es. giulia, marco)")
    p.add_argument("--voice-file", type=Path, default=None, help="File voce personalizzato (.mtv)")
    p.add_argument("--voice-transcript", default=None, help="Trascrizione voce (opzionale se esiste .json)")
    p.add_argument("--wake-word", default=None, help="Wake word LiveKit ONNX ('hey_jarvis', 'hey_livekit' o percorso .onnx)")
    p.add_argument("--wake-threshold", type=float, default=0.50, help="Soglia confidenza wake word (default: 0.50)")
    p.add_argument("--wake-timeout", type=float, default=30.0, help="Secondi di inattività prima di tornare in standby (0 = mai)")
    p.add_argument("--auto-lang", action="store_true", help="Rileva automaticamente la lingua (IT/EN/ES/PT) e adatta risposta e voce")
    p.add_argument("--mcp-config", type=Path, default=None, help="File JSON server MCP stdio (es. mcp_servers.json)")
    p.add_argument("--docs", type=Path, default=None, help="Cartella o file di documenti locali (.md/.txt) per RAG BM25 via tool search_docs")
    p.add_argument("--no-turn-detector", action="store_true", help="Usa solo EOU nativo / VAD")
    p.add_argument("--no-tools", action="store_true", help="Disabilita tool locali")
    args = p.parse_args()

    use_https = bool(args.https or (args.ssl_certfile and args.ssl_keyfile))
    host = args.host if args.host is not None else ("0.0.0.0" if use_https else "127.0.0.1")
    port = _find_available_port(host, args.port)
    if port != args.port:
        print(f"[Avviso] Porta {args.port} già occupata su {host}, uso automaticamente la porta libera {port}.")

    ssl_certfile: str | None = None
    ssl_keyfile: str | None = None
    lan_ip = _detect_lan_ip()

    if use_https:
        if args.ssl_certfile and args.ssl_keyfile:
            cert_path, key_path = args.ssl_certfile, args.ssl_keyfile
        else:
            cert_path, key_path = _ensure_local_tls_cert(lan_ip)
        ssl_certfile, ssl_keyfile = str(cert_path), str(key_path)

    cfg = WebAgentConfig(
        model=args.model,
        llm_api=args.llm_api,
        ollama_url=args.ollama_url,
        api_key=args.api_key,
        asr_engine=args.asr,
        tts_engine=args.tts,
        speaker=args.speaker,
        voice_file=args.voice_file,
        voice_transcript=args.voice_transcript,
        use_turn_detector=not args.no_turn_detector,
        enable_tools=not args.no_tools,
        wake_word=args.wake_word,
        wake_threshold=args.wake_threshold,
        wake_timeout_s=args.wake_timeout,
        auto_language=args.auto_lang,
        mcp_config=args.mcp_config,
        docs_dir=args.docs,
    )
    app = create_app(cfg)

    scheme = "https" if use_https else "http"
    local_url = f"{scheme}://127.0.0.1:{port}"
    print(f"\nLocale: {local_url}")
    if use_https or host == "0.0.0.0":
        lan_url = f"{scheme}://{lan_ip}:{port}"
        print(f"LAN / Smartphone: {lan_url}")
        if use_https and not args.ssl_certfile:
            print("(Certificato self-signed locale: al primo accesso accetta l'avviso del browser)")
        print("\nInquadra dal telefono per aprire Voice Mode:")
        segno.make(lan_url).terminal(compact=True)
    print()

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="warning",
        ssl_certfile=ssl_certfile,
        ssl_keyfile=ssl_keyfile,
    )


if __name__ == "__main__":
    main()
