"""Esempio 1: Sintesi base in italiano e inglese con misura RTF."""

import time
from pathlib import Path

import soundfile as sf
from neutts import NeuTTSMini

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

tts = NeuTTSMini(language="it", seed=42, telemetry=False)
try:
    tts.warmup()

    tests = [
        ("01_it_giulia.wav", "it", "giulia", "Buongiorno! NeuTTS Mini 1 gira completamente in locale sulla CPU."),
        ("01_it_marco.wav", "it", "marco", "L'appuntamento è il 3 maggio alle 15:30 e costa 12 euro."),
        ("01_en_amelia.wav", "en", "amelia", "It costs $5 on 3 May, running completely offline."),
    ]

    for filename, lang, speaker, text in tests:
        t0 = time.perf_counter()
        wav = tts.infer(text, speaker=speaker, language=lang)
        elapsed = time.perf_counter() - t0
        duration = len(wav) / tts.sample_rate
        out = OUTPUT_DIR / filename
        sf.write(out, wav, tts.sample_rate)
        print(f"{out} | durata={duration:.2f}s | cpu={elapsed:.2f}s | RTF={elapsed / duration:.3f}x")
finally:
    tts.close()
