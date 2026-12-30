"""Backend TTS locali su CPU: NeuTTS Mini 1 (ggml) e Kokoro-82M (ONNX)."""

from __future__ import annotations

import json
import random
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import numpy as np
from kokoro_onnx import Kokoro
from neutts import NeuTTSMini

from .language import KOKORO_DEFAULT_SPEAKERS, NEUTTS_DEFAULT_SPEAKERS

KOKORO_RELEASE_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1"
KOKORO_CACHE_DIR = Path.home() / ".cache" / "kokoro-onnx"
KOKORO_IT_DEFAULT_MAP = {
    "giulia": "if_sara",
    "marco": "im_nicola",
}


@dataclass(frozen=True)
class WordTiming:
    text: str
    start: float
    end: float


class TTSBackend(Protocol):
    sample_rate: int
    speaker_label: str

    def warmup(self) -> None: ...
    def infer(self, text: str) -> np.ndarray: ...
    def infer_stream(self, text: str) -> Generator[np.ndarray, None, None]: ...
    def infer_stream_with_words(
        self, text: str
    ) -> Generator[tuple[np.ndarray, list[WordTiming]], None, None]: ...
    def switch_voice(self, voice_name: str, voices_dir: Path = Path("output/voices")) -> str | None: ...
    def set_language(self, language: str, auto_switch_stock_voice: bool = True) -> str | None: ...
    def close(self) -> None: ...


class NeuTTSBackend:
    """Wrapper su NeuTTS Mini 1 (37M ggml, streaming nativo + voice cloning .mtv)."""

    def __init__(
        self,
        language: str = "it",
        speaker: str = "giulia",
        voice_file: Path | None = None,
        voice_transcript: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.language = language
        self.speaker = speaker
        self._fixed_seed = seed
        # Imposta un seed iniziale così NeuTTSMini non stampa "Using seed ..." su stdout
        self._tts = NeuTTSMini(
            language=language,
            seed=seed if seed is not None else random.randint(0, 2**32 - 1),
            telemetry=False,
        )
        self.sample_rate = self._tts.sample_rate
        self._loaded_custom: set[str] = set()

        if voice_file is not None:
            self._load_voice_file(voice_file, voice_transcript)
        else:
            self.speaker_label = f"neutts:{self.speaker}"

    def _load_voice_file(self, voice_file: Path, voice_transcript: str | None = None) -> None:
        voice_lang = self.language
        transcript = voice_transcript
        meta_path = voice_file.with_suffix(".json")
        if not transcript and meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            transcript = meta.get("transcript")
            voice_lang = meta.get("language", voice_lang)
        if not transcript:
            raise ValueError(
                f"Serve --voice-transcript (oppure il file {meta_path}) per caricare {voice_file}"
            )
        voice_key = f"custom_{voice_file.stem}"
        if voice_key not in self._loaded_custom:
            self._tts.add_voice(
                name=voice_key,
                audio=voice_file,
                transcript=transcript,
                language=voice_lang,
            )
            self._loaded_custom.add(voice_key)
        self.speaker = voice_key
        self.speaker_label = f"neutts:{voice_file.stem}"

    def _rotate_seed(self) -> None:
        if self._fixed_seed is None:
            self._tts._seed = random.randint(0, 2**32 - 1)

    def switch_voice(self, voice_name: str, voices_dir: Path = Path("output/voices")) -> str | None:
        """Cambia voce al volo cercando prima in output/voices/<nome>.mtv e poi tra le voci stock."""
        clean = voice_name.strip().lower()
        mtv_candidate = voices_dir / f"{clean}.mtv"
        if mtv_candidate.is_file():
            self._load_voice_file(mtv_candidate)
            return clean
        if clean in NeuTTSMini.SPEAKERS:
            self.speaker = clean
            self.speaker_label = f"neutts:{clean}"
            return clean
        return None

    def clone_voice(
        self,
        name: str,
        audio_wav: Path,
        transcript: str,
        language: str = "it",
        voices_dir: Path = Path("output/voices"),
    ) -> str:
        """Codifica una clip audio in `.mtv` + `.json`, la carica in memoria e la attiva subito."""
        safe = "".join(ch for ch in name.strip().lower() if ch.isalnum() or ch in ("_", "-"))
        if not safe:
            raise ValueError("Nome voce non valido.")
        voices_dir.mkdir(parents=True, exist_ok=True)
        mtv_path = voices_dir / f"{safe}.mtv"
        meta_path = voices_dir / f"{safe}.json"
        voice_key = f"custom_{safe}"

        self._tts.add_voice(
            name=voice_key,
            audio=audio_wav,
            transcript=transcript,
            language=language,
            save_as=mtv_path,
        )
        meta_path.write_text(
            json.dumps({"name": safe, "language": language, "transcript": transcript}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._loaded_custom.add(voice_key)
        self.speaker = voice_key
        self.speaker_label = f"neutts:{safe}"
        return safe

    def set_language(self, language: str, auto_switch_stock_voice: bool = True) -> str | None:
        """Aggiorna la lingua di sintesi; se si usa una voce stock, cambia speaker di default."""
        self.language = language
        if auto_switch_stock_voice and not self.speaker.startswith("custom_"):
            target = NEUTTS_DEFAULT_SPEAKERS.get(language)
            if target and target in NeuTTSMini.SPEAKERS and target != self.speaker:
                self.speaker = target
                self.speaker_label = f"neutts:{target}"
                return target
        return None

    def warmup(self) -> None:
        self._rotate_seed()
        self._tts.warmup()

    def infer(self, text: str) -> np.ndarray:
        self._rotate_seed()
        return self._tts.infer(text, speaker=self.speaker, language=self.language)

    def infer_stream(self, text: str) -> Generator[np.ndarray, None, None]:
        self._rotate_seed()
        yield from self._tts.infer_stream(text, speaker=self.speaker, language=self.language)

    def infer_stream_with_words(
        self, text: str
    ) -> Generator[tuple[np.ndarray, list[WordTiming]], None, None]:
        self._rotate_seed()
        for chunk, words in self._tts.infer_stream_with_words(
            text, speaker=self.speaker, language=self.language
        ):
            timings = [WordTiming(w.text, float(w.start), float(w.end)) for w in words]
            yield chunk, timings

    def close(self) -> None:
        self._tts.close()


def _download_file(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  Download {dest.name} da GitHub releases...")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
    tmp.replace(dest)
    return dest


class KokoroTTSBackend:
    """Wrapper su Kokoro-82M (ONNX CPU, voci italiane if_sara / im_nicola)."""

    def __init__(
        self,
        language: str = "it",
        speaker: str = "if_sara",
        speed: float = 1.0,
        quantized: bool = False,
    ) -> None:
        self.language = language
        self.speed = speed
        self.speaker = KOKORO_IT_DEFAULT_MAP.get(speaker, speaker)
        self.speaker_label = f"kokoro:{self.speaker}"

        model_name = "kokoro-v1.0.int8.onnx" if quantized else "kokoro-v1.0.onnx"
        model_path = _download_file(f"{KOKORO_RELEASE_BASE}/{model_name}", KOKORO_CACHE_DIR / model_name)
        voices_path = _download_file(
            f"{KOKORO_RELEASE_BASE}/voices-v1.0.bin", KOKORO_CACHE_DIR / "voices-v1.0.bin"
        )

        self._kokoro = Kokoro(str(model_path), str(voices_path))
        self.sample_rate = 24_000

    def warmup(self) -> None:
        self.infer("Ciao.")

    def infer(self, text: str) -> np.ndarray:
        samples, sr = self._kokoro.create(
            text,
            voice=self.speaker,
            speed=self.speed,
            lang=self.language,
        )
        self.sample_rate = sr
        return np.asarray(samples, dtype=np.float32)

    def infer_stream(self, text: str) -> Generator[np.ndarray, None, None]:
        # Genera la frase (veloce su CPU) e la emette a blocchi da ~170 ms per barge-in reattivo
        wav = self.infer(text)
        step = 4096
        for i in range(0, len(wav), step):
            yield wav[i : i + step]

    def infer_stream_with_words(
        self, text: str
    ) -> Generator[tuple[np.ndarray, list[WordTiming]], None, None]:
        wav = self.infer(text)
        dur = len(wav) / self.sample_rate if len(wav) else 0.0
        tokens = text.split()
        timings: list[WordTiming] = []
        if tokens and dur > 0:
            slot = dur / len(tokens)
            for idx, tok in enumerate(tokens):
                timings.append(WordTiming(tok, idx * slot, (idx + 1) * slot))
        step = 4096
        for i in range(0, len(wav), step):
            yield wav[i : i + step], (timings if i == 0 else [])

    def switch_voice(self, voice_name: str, voices_dir: Path = Path("output/voices")) -> str | None:
        clean = voice_name.strip().lower()
        mapped = KOKORO_IT_DEFAULT_MAP.get(clean, clean)
        if mapped in ("if_sara", "im_nicola") or mapped in getattr(self._kokoro, "voices", {}):
            self.speaker = mapped
            self.speaker_label = f"kokoro:{mapped}"
            return mapped
        return None

    def set_language(self, language: str, auto_switch_stock_voice: bool = True) -> str | None:
        self.language = language
        if auto_switch_stock_voice:
            target = KOKORO_DEFAULT_SPEAKERS.get(language)
            if target and target != self.speaker and target in getattr(self._kokoro, "voices", {}):
                self.speaker = target
                self.speaker_label = f"kokoro:{target}"
                return target
        return None

    def close(self) -> None:
        pass
