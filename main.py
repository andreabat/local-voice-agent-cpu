"""CLI di test locale per neuphonic/neutts-mini-1."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from neutts import NeuTTSMini

OUTPUT_DIR = Path("output")


def list_speakers() -> None:
    """Stampa tutte le voci built-in raggruppate per lingua (senza scaricare il modello)."""
    import neutts

    voices_path = Path(neutts.__file__).parent / "voices" / "voices.json"
    voices = json.loads(voices_path.read_text(encoding="utf-8"))
    by_lang: dict[str, list[str]] = {}
    for name, meta in voices.items():
        by_lang.setdefault(meta["language"], []).append(name)

    print("Voci built-in disponibili:")
    for lang in sorted(by_lang):
        print(f"  {lang}: {', '.join(sorted(by_lang[lang]))}")


def print_metrics(label: str, wav: np.ndarray, sample_rate: int, elapsed: float, out_path: Path) -> None:
    duration = len(wav) / sample_rate if len(wav) else 0.0
    rtf = elapsed / duration if duration > 0 else float("inf")
    print(f"[{label}] salvato in {out_path}")
    print(f"  durata audio : {duration:.2f} s ({sample_rate} Hz)")
    print(f"  tempo CPU    : {elapsed:.2f} s (RTF: {rtf:.3f}x)")


def run_smoke_test(tts: NeuTTSMini) -> None:
    """Esegue un test rapido in italiano e inglese."""
    samples = [
        (
            "it_giulia",
            "it",
            "giulia",
            "Ciao! Questo è un test locale di NeuTTS Mini 1 sul mio computer, completamente offline.",
        ),
        (
            "it_marco",
            "it",
            "marco",
            "Oggi il caffè costa 1,50 euro e sono le 12:30. La sintesi vocale gira solo su CPU.",
        ),
        (
            "en_amelia",
            "en",
            "amelia",
            "Hello from my own computer! NeuTTS Mini 1 runs locally on CPU in real time.",
        ),
    ]

    for tag, lang, speaker, text in samples:
        t0 = time.perf_counter()
        wav = tts.infer(text, speaker=speaker, language=lang)
        elapsed = time.perf_counter() - t0
        out_path = OUTPUT_DIR / f"{tag}.wav"
        sf.write(out_path, wav, tts.sample_rate)
        print_metrics(tag, wav, tts.sample_rate, elapsed, out_path)


def run_single(
    tts: NeuTTSMini,
    text: str,
    speaker: str | None,
    language: str,
    out_path: Path,
    with_words: bool,
    stream: bool,
) -> None:
    if stream:
        t0 = time.perf_counter()
        ttfa: float | None = None
        chunks: list[np.ndarray] = []
        words = []

        if with_words:
            for chunk, chunk_words in tts.infer_stream_with_words(
                text, speaker=speaker, language=language
            ):
                if ttfa is None and len(chunk) > 0:
                    ttfa = time.perf_counter() - t0
                if len(chunk) > 0:
                    chunks.append(chunk)
                words.extend(chunk_words)
        else:
            for chunk in tts.infer_stream(text, speaker=speaker, language=language):
                if ttfa is None and len(chunk) > 0:
                    ttfa = time.perf_counter() - t0
                if len(chunk) > 0:
                    chunks.append(chunk)

        elapsed = time.perf_counter() - t0
        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        sf.write(out_path, wav, tts.sample_rate)
        print_metrics("stream", wav, tts.sample_rate, elapsed, out_path)
        print(f"  TTFA         : {ttfa * 1000:.1f} ms" if ttfa is not None else "  TTFA         : n/a")
        print(f"  chunk totali : {len(chunks)}")
        if words:
            print("  timestamp parole:")
            for w in words:
                print(f"    {w.start:5.2f}s - {w.end:5.2f}s : {w.text}")
        return

    t0 = time.perf_counter()
    if with_words:
        wav, words = tts.infer_with_words(text, speaker=speaker, language=language)
    else:
        wav = tts.infer(text, speaker=speaker, language=language)
        words = []
    elapsed = time.perf_counter() - t0

    sf.write(out_path, wav, tts.sample_rate)
    print_metrics("infer", wav, tts.sample_rate, elapsed, out_path)
    if words:
        print("  timestamp parole:")
        for w in words:
            print(f"    {w.start:5.2f}s - {w.end:5.2f}s : {w.text}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Test locale per neuphonic/neutts-mini-1"
    )
    parser.add_argument("--list-speakers", action="store_true", help="Elenca le voci built-in ed esce")
    parser.add_argument("--text", type=str, help="Testo da sintetizzare (se omesso esegue lo smoke test IT/EN)")
    parser.add_argument("--lang", type=str, default="it", help="Lingua del testo (default: it)")
    parser.add_argument("--speaker", type=str, default=None, help="Nome voce (es. giulia, marco, amelia)")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR / "speech.wav", help="File WAV di output")
    parser.add_argument("--stream", action="store_true", help="Usa infer_stream e misura il TTFA")
    parser.add_argument("--words", action="store_true", help="Stampa i timestamp per parola")
    parser.add_argument("--seed", type=int, default=42, help="Seed deterministico (default: 42)")
    parser.add_argument("--threads", type=int, default=0, help="Thread CPU (0 = automatico)")
    parser.add_argument("--clone", type=Path, default=None, help="Audio WAV/FLAC (5-8s) o .mtv per clonare una voce")
    parser.add_argument("--transcript", type=str, default=None, help="Trascrizione esatta dell'audio passato a --clone")
    parser.add_argument("--clone-lang", type=str, default=None, help="Lingua dell'audio di riferimento (default: --lang)")
    parser.add_argument("--save-voice", type=Path, default=None, help="Salva la voce clonata in un file .mtv")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.list_speakers:
        list_speakers()
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    tts = NeuTTSMini(
        language=args.lang,
        seed=args.seed,
        n_threads=args.threads,
        telemetry=False,
    )
    try:
        speaker = args.speaker

        if args.clone is not None:
            if not args.transcript:
                raise SystemExit("Errore: --clone richiede anche --transcript con il testo esatto dell'audio.")
            clone_name = "custom_clone"
            if args.save_voice is not None:
                args.save_voice.parent.mkdir(parents=True, exist_ok=True)
            tts.add_voice(
                name=clone_name,
                audio=args.clone,
                transcript=args.transcript,
                language=args.clone_lang or args.lang,
                save_as=args.save_voice,
            )
            speaker = clone_name

        if args.text:
            run_single(
                tts=tts,
                text=args.text,
                speaker=speaker,
                language=args.lang,
                out_path=args.out,
                with_words=args.words,
                stream=args.stream,
            )
        else:
            if args.clone is not None:
                run_single(
                    tts=tts,
                    text="Ciao! Questa voce è stata clonata in locale con NeuTTS Mini 1.",
                    speaker=speaker,
                    language=args.lang,
                    out_path=args.out,
                    with_words=args.words,
                    stream=args.stream,
                )
            else:
                run_smoke_test(tts)
    finally:
        tts.close()


if __name__ == "__main__":
    main()
