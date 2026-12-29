"""Esempio 3: Voice cloning zero-shot da un file audio (5-8 secondi, pulito)."""

import sys
from pathlib import Path

import soundfile as sf
from neutts import NeuTTSMini

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def main() -> None:
    if len(sys.argv) < 3:
        print("Uso: uv run examples/03_voice_cloning.py <audio.wav> \"<trascrizione esatta>\" [lingua]")
        sys.exit(1)

    ref_audio = Path(sys.argv[1])
    ref_transcript = sys.argv[2]
    lang = sys.argv[3] if len(sys.argv) > 3 else "it"

    tts = NeuTTSMini(language=lang, seed=42, telemetry=False)
    try:
        voice_file = OUTPUT_DIR / "cloned_voice.mtv"
        tts.add_voice(
            name="mia_voce",
            audio=ref_audio,
            transcript=ref_transcript,
            language=lang,
            save_as=voice_file,
        )

        wav = tts.infer(
            "Ciao! Questa frase è stata generata usando una voce clonata in locale.",
            speaker="mia_voce",
            language=lang,
        )
        out = OUTPUT_DIR / "03_cloned.wav"
        sf.write(out, wav, tts.sample_rate)
        print(f"Audio salvato in {out}")
        print(f"Voce salvata in {voice_file} (riutilizzabile senza il WAV originale)")
    finally:
        tts.close()


if __name__ == "__main__":
    main()
