"""CLI per avviare l'agente vocale full-duplex locale in italiano."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import sounddevice as sd

from voice_agent.agent import AgentConfig, FullDuplexVoiceAgent
from voice_agent.asr import ItalianASR, TinyASRBackend
from voice_agent.llm import OllamaChat
from voice_agent.tools import LocalToolbox
from voice_agent.tts import KokoroTTSBackend, NeuTTSBackend
from voice_agent.turn_detector import LiveKitTurnDetector
from voice_agent.vad import StreamingSileroVAD
from voice_agent.wakeword import LiveKitWakeWord


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    n_out = int(round(len(audio) * target_sr / orig_sr))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def run_self_test(args: argparse.Namespace) -> None:
    """Verifica offline end-to-end di tutta la pipeline senza richiedere il microfono."""
    print("=== Self-test pipeline full-duplex (CPU) ===")

    print(f"\n1) Generazione frase di test con TTS ({args.tts})...")
    tts = (
        KokoroTTSBackend(language=args.lang, speaker=args.speaker, speed=args.speed)
        if args.tts == "kokoro"
        else NeuTTSBackend(
            language=args.lang,
            speaker=args.speaker,
            voice_file=args.voice_file,
            voice_transcript=args.voice_transcript,
            seed=42,
        )
    )
    try:
        t0 = time.perf_counter()
        wav_24k = tts.infer(
            "Ciao, come stai oggi? Dimmi una curiosità sull'Italia in una frase."
        )
        print(
            f"   TTS OK ({tts.speaker_label}: {len(wav_24k) / tts.sample_rate:.2f}s audio in {(time.perf_counter() - t0) * 1000:.0f} ms)"
        )
    finally:
        tts.close()

    wav_16k = _resample_linear(wav_24k, 24_000, 16_000)

    print("\n2) Test Silero VAD ONNX frame-by-frame...")
    vad = StreamingSileroVAD()
    probs = []
    for i in range(0, len(wav_16k) - 512, 512):
        probs.append(vad.speech_prob(wav_16k[i : i + 512]))
    speech_frames = sum(p >= 0.5 for p in probs)
    print(f"   VAD OK ({speech_frames}/{len(probs)} frame con parlato rilevato, max={max(probs):.3f})")

    print(f"\n3) Test ASR ({args.asr})...")
    asr = TinyASRBackend(language=args.lang) if args.asr == "tinyasr" else ItalianASR()
    try:
        if isinstance(asr, TinyASRBackend):
            stream = asr.open_stream()
            partials = 0
            t0 = time.perf_counter()
            for i in range(0, len(wav_16k), 512):
                upd = stream.push(wav_16k[i : i + 512])
                if upd.changed and upd.display_text:
                    partials += 1
            t_fin = time.perf_counter()
            transcript = stream.finish()
            fin_ms = (time.perf_counter() - t_fin) * 1000
            tot_ms = (time.perf_counter() - t0) * 1000
            print(
                f"   ASR LIVE OK ({asr.label}) | {partials} aggiornamenti live | "
                f"finish={fin_ms:.0f} ms (tot={tot_ms:.0f} ms) -> \"{transcript}\""
            )
        else:
            t0 = time.perf_counter()
            transcript = asr.transcribe(wav_16k)
            print(f"   ASR OK ({asr.label}) in {(time.perf_counter() - t0) * 1000:.0f} ms -> \"{transcript}\"")
    finally:
        asr.close()

    print("\n4) Test LiveKit Turn Detector (v0.4.1-intl ONNX INT8)...")
    td = LiveKitTurnDetector()
    for sample in [transcript, "Aspetta, fammi pensare un attimo perché"]:
        t0 = time.perf_counter()
        pred = td.predict([], sample, language=args.lang)
        ms = (time.perf_counter() - t0) * 1000
        print(
            f"   \"{sample}\" -> EOU={pred.probability:.4f} (soglia {pred.threshold:.4f}) "
            f"finito={pred.is_end_of_turn} ({ms:.0f} ms)"
        )

    print(f"\n5) Test Ollama streaming + tool calling ({args.model})...")
    toolbox = LocalToolbox() if not args.no_tools else None
    llm = OllamaChat(model=args.model, base_url=args.ollama_url, toolbox=toolbox)
    try:
        llm.warmup()
        t0 = time.perf_counter()
        sentences = list(llm.stream_sentences([{"role": "user", "content": "Che giorno è oggi e che ore sono?"}]))
        print(f"   LLM+Tools OK in {(time.perf_counter() - t0) * 1000:.0f} ms -> \"{' '.join(sentences)}\"")
    finally:
        llm.close()
        if toolbox is not None:
            toolbox.close()

    if args.wake_word:
        print(f"\n6) Test LiveKit WakeWord ({args.wake_word})...")
        ww = LiveKitWakeWord(model_spec=args.wake_word, threshold=args.wake_threshold)
        phrase = ww.name.replace("_", " ")
        en_tts = NeuTTSBackend(language="en", speaker="oscar", seed=42)
        try:
            ww_wav_24k = en_tts.infer(f"{phrase}!")
        finally:
            en_tts.close()
        ww_wav_16k = _resample_linear(ww_wav_24k, 24_000, 16_000)
        pad = np.zeros(4800, dtype=np.float32)
        clip = np.concatenate([pad, ww_wav_16k, pad])
        t0 = time.perf_counter()
        hit = None
        for i in range(0, len(clip), 512):
            h = ww.process_frame(clip[i : i + 512])
            if h is not None:
                hit = h
                break
        ms = (time.perf_counter() - t0) * 1000
        if hit is not None:
            print(f"   WakeWord OK ({ww.label}): rilevato '{hit.name}' (score={hit.score:.3f}) in {ms:.1f} ms")
        else:
            print(f"   WakeWord caricato ({ww.label}) e processato in {ms:.1f} ms (score sotto soglia {ww.threshold})")

    print("\nSelf-test completato con successo!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Agente vocale full-duplex locale in italiano")
    p.add_argument("--model", default="qwen3:8b", help="Modello LLM (es. qwen3:8b, qwen2.5:3b)")
    p.add_argument("--llm-api", choices=["ollama", "openai"], default="ollama", help="Protocollo LLM: ollama (default) o openai (/v1/chat/completions per llama-server, LM Studio, vLLM, MLX)")
    p.add_argument("--ollama-url", "--api-base", dest="ollama_url", default="http://localhost:11434", help="URL base LLM (default: http://localhost:11434; es. http://localhost:8080/v1 per llama-server)")
    p.add_argument("--api-key", default=None, help="API key opzionale per endpoint OpenAI-compatible (oppure env OPENAI_API_KEY)")
    p.add_argument("--asr", choices=["parakeet", "tinyasr"], default="parakeet", help="Motore ASR: parakeet (ONNX INT8) o tinyasr (Rust INT4)")
    p.add_argument("--tts", choices=["neutts", "kokoro"], default="neutts", help="Motore TTS: neutts o kokoro (default: neutts)")
    p.add_argument("--speaker", default="giulia", help="Voce (NeuTTS: giulia/marco; Kokoro: if_sara/im_nicola)")
    p.add_argument("--speed", type=float, default=1.0, help="Velocità voce Kokoro (es. 0.95 - 1.15, default: 1.0)")
    p.add_argument("--voice-file", type=Path, default=None, help="File voce personalizzato (.mtv o .wav, solo NeuTTS)")
    p.add_argument("--voice-transcript", default=None, help="Trascrizione della voce (opzionale se esiste il .json)")
    p.add_argument("--lang", default="it", help="Lingua (default: it)")
    p.add_argument("--auto-lang", action="store_true", help="Rileva automaticamente la lingua (IT/EN/ES/PT) e adatta risposta e voce")
    p.add_argument("--mcp-config", type=Path, default=None, help="File JSON server MCP stdio (es. mcp_servers.json)")
    p.add_argument("--docs", type=Path, default=None, help="Cartella o file di documenti locali (.md/.txt) per RAG BM25 via tool search_docs")
    p.add_argument("--no-turn-detector", action="store_true", help="Disabilita LiveKit Turn Detector (solo VAD)")
    p.add_argument("--no-tools", action="store_true", help="Disabilita tool calling locale (ora, meteo, timer, note, wikipedia)")
    p.add_argument("--session", default=None, help="Nome sessione per salvare/riprendere la cronologia (output/sessions/<nome>.json)")
    p.add_argument("--no-barge-in", action="store_true", help="Disabilita interruzione mentre l'agente parla")
    p.add_argument("--vad-threshold", type=float, default=0.50, help="Soglia Silero VAD (default: 0.50)")
    p.add_argument("--short-silence-ms", type=int, default=350, help="Pausa prima del check EOU (ms, default: 350)")
    p.add_argument("--long-silence-ms", type=int, default=1600, help="Pausa massima prima del commit (ms)")
    p.add_argument("--input-device", default=None, help="ID o nome dispositivo microfono")
    p.add_argument("--output-device", default=None, help="ID o nome dispositivo speaker")
    p.add_argument("--list-devices", action="store_true", help="Mostra i dispositivi audio ed esce")
    p.add_argument("--wake-word", default=None, help="Wake word LiveKit ONNX ('hey_jarvis', 'hey_livekit' o percorso .onnx)")
    p.add_argument("--wake-threshold", type=float, default=0.50, help="Soglia confidenza wake word (default: 0.50)")
    p.add_argument("--wake-timeout", type=float, default=30.0, help="Secondi di inattività prima di tornare in standby (0 = mai)")
    p.add_argument("--self-test", action="store_true", help="Esegue test end-to-end senza microfono")
    return p


def _parse_device(val: str | None) -> int | str | None:
    if val is None:
        return None
    return int(val) if val.isdigit() else val


def main() -> None:
    args = build_parser().parse_args()

    if args.list_devices:
        print(sd.query_devices())
        return

    if args.self_test:
        run_self_test(args)
        return

    cfg = AgentConfig(
        model=args.model,
        llm_api=args.llm_api,
        ollama_url=args.ollama_url,
        api_key=args.api_key,
        asr_engine=args.asr,
        tts_engine=args.tts,
        speaker=args.speaker,
        speed=args.speed,
        language=args.lang,
        voice_file=args.voice_file,
        voice_transcript=args.voice_transcript,
        use_turn_detector=not args.no_turn_detector,
        enable_tools=not args.no_tools,
        session=args.session,
        barge_in=not args.no_barge_in,
        vad_threshold=args.vad_threshold,
        short_silence_ms=args.short_silence_ms,
        long_silence_ms=args.long_silence_ms,
        input_device=_parse_device(args.input_device),
        output_device=_parse_device(args.output_device),
        wake_word=args.wake_word,
        wake_threshold=args.wake_threshold,
        wake_timeout_s=args.wake_timeout,
        auto_language=args.auto_lang,
        mcp_config=args.mcp_config,
        docs_dir=args.docs,
    )
    agent = FullDuplexVoiceAgent(cfg)
    agent.run()


if __name__ == "__main__":
    main()
