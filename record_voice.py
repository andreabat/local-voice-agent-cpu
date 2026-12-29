"""Registra 6-7 secondi dal microfono (o usa un WAV esistente) e crea una voce .mtv espressiva per NeuTTS Mini 1."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from neutts import NeuTTSMini

from voice_agent.asr import ItalianASR

VOICES_DIR = Path("output/voices")
RECORD_SR = 24_000


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    n_out = int(round(len(audio) * target_sr / orig_sr))
    x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def record_mic(seconds: float, device: int | str | None) -> np.ndarray:
    print(f"\nPreparati a parlare con tono naturale ed espressivo per {seconds:.0f} secondi...")
    print('Esempio di frase da leggere: "Ehi, ciao! Che bello sentirti, guarda: oggi ho proprio voglia di fare due chiacchiere e scoprire qualcosa di nuovo!"')
    for n in (3, 2, 1):
        print(f"  {n}...", flush=True)
        time.sleep(1.0)
    print("  >>> REGISTRAZIONE IN CORSO <<<", flush=True)

    frames = int(seconds * RECORD_SR)
    audio = sd.rec(frames, samplerate=RECORD_SR, channels=1, dtype="float32", device=device)
    sd.wait()
    print("  >>> FINE REGISTRAZIONE <<<\n")
    return audio[:, 0].copy()


def main() -> None:
    p = argparse.ArgumentParser(description="Crea una voce .mtv personalizzata per NeuTTS Mini 1")
    p.add_argument("--name", default="mia_voce", help="Nome della voce (salvata in output/voices/<name>.mtv)")
    p.add_argument("--seconds", type=float, default=6.5, help="Durata registrazione dal microfono (default: 6.5 s)")
    p.add_argument("--from-file", type=Path, default=None, help="Usa un file WAV/FLAC esistente invece del microfono")
    p.add_argument("--transcript", type=str, default=None, help="Trascrizione esatta (se omessa usa Parakeet ASR)")
    p.add_argument("--lang", default="it", help="Lingua della registrazione (default: it)")
    p.add_argument("--input-device", default=None, help="ID o nome microfono")
    p.add_argument("--no-play", action="store_true", help="Non riprodurre l'anteprima audio alla fine")
    args = p.parse_args()

    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    wav_path = VOICES_DIR / f"{args.name}.wav"
    mtv_path = VOICES_DIR / f"{args.name}.mtv"
    meta_path = VOICES_DIR / f"{args.name}.json"
    preview_path = VOICES_DIR / f"{args.name}_preview.wav"

    if args.from_file is not None:
        audio, sr = sf.read(args.from_file, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        source_wav = args.from_file
    else:
        dev = int(args.input_device) if args.input_device and args.input_device.isdigit() else args.input_device
        audio = record_mic(args.seconds, dev)
        sr = RECORD_SR
        sf.write(wav_path, audio, sr)
        source_wav = wav_path
        print(f"Registrazione salvata in {wav_path}")

    transcript = args.transcript
    if not transcript:
        print("Trascrizione automatica con Parakeet TDT 0.6B v3...")
        asr = ItalianASR()
        audio_16k = _resample_linear(audio, sr, 16_000)
        detected = asr.transcribe(audio_16k)
        print(f'Trascrizione rilevata: "{detected}"')
        edited = input("Premi Invio per confermare, oppure scrivi la trascrizione esatta: ").strip()
        transcript = edited or detected

    if not transcript:
        raise SystemExit("Errore: trascrizione vuota.")

    print(f"\nCodifica voce in {mtv_path} (al primo avvio scarica il voice encoder da ~50 MB)...")
    tts = NeuTTSMini(language=args.lang, telemetry=False)
    try:
        tts.add_voice(
            name=args.name,
            audio=source_wav,
            transcript=transcript,
            language=args.lang,
            save_as=mtv_path,
        )
        meta_path.write_text(
            json.dumps({"name": args.name, "language": args.lang, "transcript": transcript}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Voce salvata: {mtv_path} (+ metadati {meta_path})")

        preview_text = "Ehi, ciao! Allora, come ti sembra questa nuova voce? Spero sia molto più calda ed espressiva!"
        wav_preview = tts.infer(preview_text, speaker=args.name, language=args.lang)
        sf.write(preview_path, wav_preview, tts.sample_rate)
        print(f"Anteprima salvata in {preview_path}")

        if not args.no_play:
            print("Riproduzione anteprima...")
            sd.play(wav_preview, samplerate=tts.sample_rate)
            sd.wait()
    finally:
        tts.close()

    print(f"\nPer usarla nell'agente full-duplex:\n  uv run voice_chat.py --voice-file {mtv_path}")


if __name__ == "__main__":
    main()
