"""Wake word detector locale su CPU basato su LiveKit WakeWord (ONNX)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
from livekit.wakeword import WakeWordModel

BUILTIN_WAKEWORD_URLS: dict[str, str] = {
    "hey_jarvis": "https://github.com/livekit/livekit-wakeword/releases/latest/download/hey_jarvis.onnx",
    "hey_livekit": "https://github.com/livekit/livekit-wakeword/releases/latest/download/hey_livekit.onnx",
}

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "livekit-wakeword"


@dataclass(frozen=True)
class WakeWordHit:
    name: str
    score: float


def resolve_wakeword_model(spec: str, cache_dir: Path = DEFAULT_CACHE_DIR) -> Path:
    """Risolve un nome built-in ('hey_jarvis', 'hey_livekit') o un percorso .onnx locale."""
    p = Path(spec).expanduser()
    if p.is_file():
        return p

    key = spec.strip().lower().replace("-", "_").replace(" ", "_")
    if key.endswith(".onnx"):
        key = key[:-5]
    if key not in BUILTIN_WAKEWORD_URLS:
        avail = ", ".join(sorted(BUILTIN_WAKEWORD_URLS))
        raise FileNotFoundError(
            f"Wake word '{spec}' non trovato come file locale né tra i modelli built-in ({avail})."
        )

    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{key}.onnx"
    if target.is_file() and target.stat().st_size > 100_000:
        return target

    url = BUILTIN_WAKEWORD_URLS[key]
    print(f"Download modello LiveKit WakeWord '{key}' da GitHub Releases...", flush=True)
    tmp = target.with_suffix(".onnx.tmp")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=65536):
                f.write(chunk)
    tmp.replace(target)
    return target


def make_wake_chime(sample_rate: int = 24_000) -> np.ndarray:
    """Genera un breve chime morbido a due note (C5 -> G5, ~180 ms) in PCM float32."""
    dur1, dur2 = 0.08, 0.11
    t1 = np.linspace(0.0, dur1, int(sample_rate * dur1), endpoint=False, dtype=np.float32)
    t2 = np.linspace(0.0, dur2, int(sample_rate * dur2), endpoint=False, dtype=np.float32)
    env1 = np.sin(np.pi * t1 / dur1).astype(np.float32)
    env2 = np.sin(np.pi * t2 / dur2).astype(np.float32)
    tone1 = 0.18 * env1 * np.sin(2.0 * np.pi * 523.25 * t1).astype(np.float32)
    tone2 = 0.20 * env2 * np.sin(2.0 * np.pi * 783.99 * t2).astype(np.float32)
    return np.concatenate([tone1, tone2])


class LiveKitWakeWord:
    """Wrapper streaming per `livekit-wakeword` ONNX su CPU (16 kHz mono)."""

    SAMPLE_RATE = 16_000

    def __init__(
        self,
        model_spec: str = "hey_jarvis",
        threshold: float = 0.50,
        debounce_s: float = 1.5,
        sample_rate: int = SAMPLE_RATE,
    ) -> None:
        self.model_path = resolve_wakeword_model(model_spec)
        self.name = self.model_path.stem
        self.threshold = float(threshold)
        self.debounce_s = float(debounce_s)
        self._last_trigger = 0.0
        self._model = WakeWordModel(models=[self.model_path], sample_rate=sample_rate)

    @property
    def label(self) -> str:
        return f"LiveKit WakeWord ({self.name})"

    def reset(self) -> None:
        self._model.reset()

    def process_frame(self, frame_16k: np.ndarray) -> WakeWordHit | None:
        """Elabora un frame audio (qualsiasi lunghezza @ 16 kHz) e ritorna WakeWordHit se attivato."""
        scores = self._model.predict(frame_16k)
        score = float(scores.get(self.name, 0.0))
        self.last_score = score
        if score >= self.threshold:
            now = time.monotonic()
            if now - self._last_trigger >= self.debounce_s:
                self._last_trigger = now
                self._model.reset()
                return WakeWordHit(name=self.name, score=score)
        return None
