"""Backend ASR locali su CPU: NVIDIA Parakeet TDT 0.6B v3 (ONNX INT8) e Telegram TinyASR (Rust INT4)."""

from __future__ import annotations

import ctypes as C
import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import onnx_asr
from huggingface_hub import hf_hub_download

TINYASR_CACHE_DIR = Path.home() / ".cache" / "tinyasr"
TINYASR_HF_REPO = "TelegramMessenger/TinyASR"


class ASRBackend(Protocol):
    SAMPLE_RATE: int
    label: str

    def transcribe(self, audio_16k: np.ndarray) -> str: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class StreamUpdate:
    display_text: str
    committed_text: str
    eou_prob: float | None = None
    changed: bool = False


class TinyASRStreamSession:
    """Sessione live streaming per TinyASR (parole parziali in tempo reale + EOU nativo)."""

    def __init__(self, lib: C.CDLL, models: C.c_void_p, language: str, beam: int = 4) -> None:
        self._lib = lib
        err = C.create_string_buffer(512)
        self._handle = lib.tinyasr_session_new(
            models,
            language.encode("utf-8"),
            None,
            beam,
            0,
            err,
            len(err),
        )
        if not self._handle:
            raise RuntimeError(f"tinyasr_session_new fallita: {err.value.decode('utf-8', 'replace')}")
        self._committed: list[str] = []
        self._open_text: str = ""
        self._last_display: str = ""
        self.last_eou_prob: float | None = None

    def _consume_events(self, raw: bytes | None) -> float | None:
        if not raw:
            return None
        eou_prob: float | None = None
        for ev in json.loads(raw.decode("utf-8")):
            ev_type = ev.get("type")
            if ev_type == "commit":
                for w in ev.get("words", []):
                    t = w.get("text", "")
                    if t:
                        self._committed.append(t)
                self._open_text = ""
            elif ev_type == "replace":
                self._committed = [w.get("text", "") for w in ev.get("words", []) if w.get("text")]
                self._open_text = ""
            elif ev_type == "partial":
                words = [w.get("text", "") for w in ev.get("open", []) if w.get("text")]
                words += [w.get("text", "") for w in ev.get("tail", []) if w.get("text")]
                self._open_text = " ".join(words)
            elif ev_type == "eou":
                eou_prob = float(ev.get("p", 0.0))
                self.last_eou_prob = eou_prob
        return eou_prob

    @property
    def display_text(self) -> str:
        committed = " ".join(self._committed).strip()
        if committed and self._open_text:
            return f"{committed} {self._open_text}".strip()
        return committed or self._open_text

    def push(self, frame_16k: np.ndarray) -> StreamUpdate:
        if not self._handle or frame_16k.size == 0:
            return StreamUpdate(self.display_text, " ".join(self._committed).strip(), None, False)
        chunk = np.ascontiguousarray(frame_16k, dtype=np.float32).reshape(-1)
        raw = self._lib.tinyasr_session_push(
            self._handle,
            chunk.ctypes.data_as(C.POINTER(C.c_float)),
            len(chunk),
        )
        eou_prob = self._consume_events(raw)
        disp = self.display_text
        changed = disp != self._last_display
        self._last_display = disp
        return StreamUpdate(
            display_text=disp,
            committed_text=" ".join(self._committed).strip(),
            eou_prob=eou_prob,
            changed=changed,
        )

    def finish(self) -> str:
        if not self._handle:
            return self.display_text
        try:
            raw = self._lib.tinyasr_session_finish(self._handle)
            self._consume_events(raw)
            return self.display_text
        finally:
            self.close()

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.tinyasr_session_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class ItalianASR:
    """Trascrizione locale su CPU con Parakeet TDT 0.6B v3 multilingua (ONNX INT8, 25 lingue incl. IT)."""

    SAMPLE_RATE = 16_000

    def __init__(self, model_name: str = "nemo-parakeet-tdt-0.6b-v3", quantization: str = "int8") -> None:
        self.model_name = model_name
        self.label = "parakeet-tdt-0.6b-v3"
        self._model = onnx_asr.load_model(
            model_name,
            quantization=quantization,
            providers=["CPUExecutionProvider"],
        )

    def transcribe(self, audio_16k: np.ndarray) -> str:
        """Trascrive un buffer mono float32 a 16 kHz."""
        if audio_16k.size == 0:
            return ""
        audio = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        text = self._model.recognize(audio, sample_rate=self.SAMPLE_RATE)
        return str(text).strip()

    def close(self) -> None:
        pass


def _ensure_uncompressed_tinyasr_file(filename: str) -> Path:
    """Restituisce il file decompresso (.tzf o .onnx) in ~/.cache/tinyasr/models/."""
    dest = TINYASR_CACHE_DIR / "models" / filename
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    gz_path = Path(hf_hub_download(TINYASR_HF_REPO, f"models/{filename}.gz"))
    with gzip.open(gz_path, "rb") as src, dest.open("wb") as out:
        out.write(src.read())
    return dest


class TinyASRBackend:
    """Wrapper ctypes su libtinyasr.so (Telegram TinyASR, Zipformer INT4 ~35 MiB, Rust SIMD)."""

    SAMPLE_RATE = 16_000

    def __init__(
        self,
        language: str = "it",
        model_file: str = "en-es-it-pt.tzf",
        threads: int = 4,
        beam: int = 4,
        lib_path: Path | None = None,
    ) -> None:
        self.language = language.replace("_", "-").split("-")[0].lower()
        self.beam = beam
        self.label = f"tinyasr:{Path(model_file).stem}"

        so_path = lib_path or (TINYASR_CACHE_DIR / "libtinyasr.so")
        if not so_path.is_file():
            raise FileNotFoundError(
                f"Libreria {so_path} non trovata. Compila dkaraush/tinyasr con: "
                "cargo rustc --release --features c-api --crate-type cdylib"
            )

        self._lib = C.CDLL(str(so_path))
        self._bind_c_api()

        asr_path = _ensure_uncompressed_tinyasr_file(model_file)
        vad_path = _ensure_uncompressed_tinyasr_file("silero_vad.onnx")

        err = C.create_string_buffer(512)
        self._models = self._lib.tinyasr_load_file(
            str(asr_path).encode("utf-8"),
            str(vad_path).encode("utf-8"),
            err,
            len(err),
        )
        if not self._models:
            raise RuntimeError(f"Errore caricamento TinyASR: {err.value.decode('utf-8', 'replace')}")
        if threads > 1:
            self._lib.tinyasr_set_threads(self._models, threads)

    def _bind_c_api(self) -> None:
        lib = self._lib
        lib.tinyasr_load_file.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_size_t]
        lib.tinyasr_load_file.restype = C.c_void_p
        lib.tinyasr_set_threads.argtypes = [C.c_void_p, C.c_uint32]
        lib.tinyasr_set_threads.restype = None
        lib.tinyasr_free.argtypes = [C.c_void_p]
        lib.tinyasr_free.restype = None

        lib.tinyasr_file_new.argtypes = [C.c_void_p, C.c_char_p, C.c_uint32, C.c_char_p, C.c_size_t]
        lib.tinyasr_file_new.restype = C.c_void_p
        lib.tinyasr_file_push.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_size_t]
        lib.tinyasr_file_push.restype = None
        lib.tinyasr_file_finish.argtypes = [C.c_void_p]
        lib.tinyasr_file_finish.restype = None
        lib.tinyasr_file_next.argtypes = [C.c_void_p]
        lib.tinyasr_file_next.restype = C.c_char_p
        lib.tinyasr_file_free.argtypes = [C.c_void_p]
        lib.tinyasr_file_free.restype = None

        lib.tinyasr_session_new.argtypes = [
            C.c_void_p,
            C.c_char_p,
            C.c_void_p,
            C.c_uint32,
            C.c_int,
            C.c_char_p,
            C.c_size_t,
        ]
        lib.tinyasr_session_new.restype = C.c_void_p
        lib.tinyasr_session_push.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_size_t]
        lib.tinyasr_session_push.restype = C.c_char_p
        lib.tinyasr_session_finish.argtypes = [C.c_void_p]
        lib.tinyasr_session_finish.restype = C.c_char_p
        lib.tinyasr_session_free.argtypes = [C.c_void_p]
        lib.tinyasr_session_free.restype = None

    def open_stream(self) -> TinyASRStreamSession:
        """Apre una sessione live streaming parola-per-parola."""
        if not self._models:
            raise RuntimeError("Modello TinyASR chiuso")
        return TinyASRStreamSession(self._lib, self._models, self.language, beam=self.beam)

    def transcribe(self, audio_16k: np.ndarray) -> str:
        """Trascrive un buffer mono float32 a 16 kHz tramite tinyasr_file (full-context second pass)."""
        if audio_16k.size == 0 or not self._models:
            return ""
        audio = np.ascontiguousarray(audio_16k, dtype=np.float32).reshape(-1)
        err = C.create_string_buffer(512)
        handle = self._lib.tinyasr_file_new(
            self._models,
            self.language.encode("utf-8"),
            self.beam,
            err,
            len(err),
        )
        if not handle:
            raise RuntimeError(f"tinyasr_file_new fallita: {err.value.decode('utf-8', 'replace')}")

        words: list[str] = []
        try:
            self._lib.tinyasr_file_push(
                handle,
                audio.ctypes.data_as(C.POINTER(C.c_float)),
                len(audio),
            )
            self._lib.tinyasr_file_finish(handle)
            while True:
                raw = self._lib.tinyasr_file_next(handle)
                if not raw:
                    break
                items = json.loads(raw.decode("utf-8"))
                for item in items:
                    txt = item.get("text", "")
                    if txt:
                        words.append(txt)
        finally:
            self._lib.tinyasr_file_free(handle)

        return " ".join(words).strip()

    def close(self) -> None:
        if getattr(self, "_models", None):
            self._lib.tinyasr_free(self._models)
            self._models = None

    def __del__(self) -> None:
        self.close()
