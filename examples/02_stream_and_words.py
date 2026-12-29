"""Esempio 2: Streaming (misura TTFA) e timestamp per singola parola."""

import time
from pathlib import Path

import numpy as np
import soundfile as sf
from neutts import NeuTTSMini

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

TEXT = "Segui le parole una dopo l'altra mentre l'audio viene generato in streaming."

tts = NeuTTSMini(language="it", seed=42, telemetry=False)
try:
    tts.warmup()

    t0 = time.perf_counter()
    ttfa = None
    chunks = []
    all_words = []

    for chunk, words in tts.infer_stream_with_words(TEXT, speaker="giulia", language="it"):
        if ttfa is None and len(chunk) > 0:
            ttfa = (time.perf_counter() - t0) * 1000
        if len(chunk) > 0:
            chunks.append(chunk)
        all_words.extend(words)

    elapsed = time.perf_counter() - t0
    wav = np.concatenate(chunks)
    out = OUTPUT_DIR / "02_stream_words.wav"
    sf.write(out, wav, tts.sample_rate)

    print(f"Salvato: {out}")
    print(f"TTFA (Time To First Audio): {ttfa:.1f} ms")
    print(f"Tempo totale: {elapsed:.2f} s | Chunk: {len(chunks)}")
    print("\nTimestamp parole:")
    for w in all_words:
        print(f"  {w.start:5.2f}s -> {w.end:5.2f}s : {w.text}")
finally:
    tts.close()
