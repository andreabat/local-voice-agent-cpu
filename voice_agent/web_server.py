"""Server FastAPI + WebSocket full-duplex per l'interfaccia web Voice Mode."""

from __future__ import annotations

import asyncio
import base64
import collections
import json
import queue
import re
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from .asr import ASRBackend, ItalianASR, TinyASRBackend, TinyASRStreamSession
from .language import LANGUAGE_LABELS, detect_language
from .llm import create_llm_client
from .tools import LocalToolbox
from .tts import KokoroTTSBackend, NeuTTSBackend, TTSBackend
from .turn_detector import LiveKitTurnDetector
from .vad import StreamingSileroVAD
from .wakeword import LiveKitWakeWord, WakeWordHit, make_wake_chime

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


class CloneVoiceRequest(BaseModel):
    name: str
    language: str = "it"
    pcm16_b64: str
    sample_rate: int = 16_000
    transcript: str = ""


@dataclass
class WebAgentConfig:
    model: str = "qwen3:8b"
    llm_api: str = "ollama"
    ollama_url: str = "http://localhost:11434"
    api_key: str | None = None
    asr_engine: str = "tinyasr"
    tts_engine: str = "neutts"
    speaker: str = "giulia"
    speed: float = 1.0
    language: str = "it"
    voice_file: Path | None = None
    voice_transcript: str | None = None
    use_turn_detector: bool = True
    enable_tools: bool = True
    vad_threshold: float = 0.50
    barge_in_threshold: float = 0.65
    barge_in_ms: int = 250
    short_silence_ms: int = 350
    long_silence_ms: int = 1600
    wake_word: str | None = None
    wake_threshold: float = 0.50
    wake_timeout_s: float = 30.0
    auto_language: bool = False
    mcp_config: Path | None = None
    docs_dir: Path | None = None


class SharedVoiceRuntime:
    """Carica i modelli una sola volta su CPU e li condivide tra le sessioni browser."""

    def __init__(self, cfg: WebAgentConfig) -> None:
        self.cfg = cfg
        self.lock = threading.Lock()
        self._active_notify: Any = None

        print("Caricamento modelli locali su CPU per Voice Mode Web...")
        t0 = time.perf_counter()
        self.vad = StreamingSileroVAD()
        print("  [1/5] Silero VAD ONNX pronto")

        self.asr: ASRBackend
        if cfg.asr_engine == "tinyasr":
            self.asr = TinyASRBackend(language=cfg.language)
        else:
            self.asr = ItalianASR()
        print(f"  [2/5] ASR {self.asr.label} pronto")

        self.turn_detector = LiveKitTurnDetector() if cfg.use_turn_detector else None
        print(
            "  [3/5] LiveKit Turn Detector pronto"
            if self.turn_detector
            else "  [3/5] Turn Detector: EOU nativo / VAD"
        )

        self.tts: TTSBackend
        if cfg.tts_engine == "kokoro":
            self.tts = KokoroTTSBackend(language=cfg.language, speaker=cfg.speaker, speed=cfg.speed)
        else:
            self.tts = NeuTTSBackend(
                language=cfg.language,
                speaker=cfg.speaker,
                voice_file=cfg.voice_file,
                voice_transcript=cfg.voice_transcript,
            )
        self.tts.warmup()
        print(f"  [4/5] TTS {self.tts.speaker_label} pronto")

        self.toolbox = (
            LocalToolbox(
                on_timer_fire=self._handle_timer_fire,
                mcp_config=cfg.mcp_config,
                docs_dir=cfg.docs_dir,
            )
            if cfg.enable_tools
            else None
        )
        self.llm = create_llm_client(
            api=cfg.llm_api,
            model=cfg.model,
            base_url=cfg.ollama_url,
            api_key=cfg.api_key,
            toolbox=self.toolbox,
        )
        try:
            self.llm.warmup()
            print(f"  [5/5] LLM {cfg.llm_api} ({cfg.model}) pronto")
        except Exception as exc:
            print(f"  [5/5] Avviso warmup LLM: {exc}")

        self.wake_word: LiveKitWakeWord | None = None
        self.wake_chime: np.ndarray | None = None
        if cfg.wake_word:
            self.wake_word = LiveKitWakeWord(
                model_spec=cfg.wake_word,
                threshold=cfg.wake_threshold,
            )
            self.wake_chime = make_wake_chime(self.tts.sample_rate)
            print(
                f"  [Wake] {self.wake_word.label} pronto "
                f"(soglia={self.wake_word.threshold:.2f}, timeout={cfg.wake_timeout_s:.0f}s)"
            )
        print(f"Server Voice Mode pronto in {time.perf_counter() - t0:.1f} s.")

    def _handle_timer_fire(self, message: str) -> None:
        if self._active_notify is not None:
            self._active_notify(message)

    def available_voices(self) -> list[str]:
        voices_dir = Path("output/voices")
        custom = sorted(p.stem for p in voices_dir.glob("*.mtv")) if voices_dir.is_dir() else []
        if self.cfg.tts_engine == "kokoro":
            return ["if_sara", "im_nicola"]
        stock = ["giulia", "marco", "amelia", "oscar"]
        return custom + [v for v in stock if v not in custom]

    def available_models(self) -> list[str]:
        return self.llm.list_models()

    def close(self) -> None:
        if self.toolbox is not None:
            self.toolbox.close()
        self.asr.close()
        self.llm.close()
        self.tts.close()


class WebVoiceSession:
    """Gestisce una singola connessione WebSocket full-duplex."""

    FRAME_SAMPLES = 512  # 32 ms @ 16 kHz
    FRAME_MS = 32

    def __init__(self, runtime: SharedVoiceRuntime, ws: WebSocket, loop: asyncio.AbstractEventLoop) -> None:
        self.rt = runtime
        self.ws = ws
        self.loop = loop

        self._stop = threading.Event()
        self._cancel = threading.Event()
        self._speaking = threading.Event()
        self._standby_requested = threading.Event()
        self._awake = self.rt.wake_word is None
        self._last_activity = time.monotonic()
        self._current_language = self.rt.cfg.language
        self._history: list[dict[str, Any]] = []
        self._history_lock = threading.Lock()
        self._resp_thread: threading.Thread | None = None
        self._sentence_seq = 0

        self._pcm_buf = np.zeros(0, dtype=np.float32)
        self._pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=10)
        self._speech_frames: list[np.ndarray] = []
        self._live_stream: TinyASRStreamSession | None = None
        self._use_live_asr = isinstance(self.rt.asr, TinyASRBackend)

        self._in_speech = False
        self._speech_ms = 0
        self._silence_ms = 0
        self._barge_in_ms = 0
        self._eou_checked = False
        self._cached_transcript = ""

        self.rt.vad.reset()
        if self.rt.wake_word is not None:
            self.rt.wake_word.reset()
        self.rt._active_notify = self.speak_notification

    @property
    def in_standby(self) -> bool:
        return not self._awake

    def set_standby(self, standby: bool, hit: WakeWordHit | None = None) -> None:
        if self.rt.wake_word is None:
            return
        if standby:
            self.interrupt()
            self._reset_utterance()
            self._awake = False
            self.rt.wake_word.reset()
            self._emit_json({"type": "state", "state": "standby"})
        else:
            self._standby_requested.clear()
            self._awake = True
            self._last_activity = time.monotonic()
            self.rt.vad.reset()
            self._pre_roll.clear()
            if hit is not None:
                self._emit_json({"type": "wake_hit", "name": hit.name, "score": round(hit.score, 2)})
            if self.rt.wake_chime is not None:
                self._emit_audio(self.rt.wake_chime)
            self._emit_json({"type": "state", "state": "idle"})

    def _emit_json(self, payload: dict[str, Any]) -> None:
        if self._stop.is_set():
            return
        asyncio.run_coroutine_threadsafe(self.ws.send_text(json.dumps(payload)), self.loop)

    def _emit_audio(self, samples: np.ndarray) -> None:
        if self._stop.is_set() or samples.size == 0:
            return
        raw = np.ascontiguousarray(samples, dtype=np.float32).tobytes()
        asyncio.run_coroutine_threadsafe(self.ws.send_bytes(raw), self.loop)

    def _reset_utterance(self) -> None:
        if self._live_stream is not None:
            self._live_stream.close()
            self._live_stream = None
        self._in_speech = False
        self._speech_frames.clear()
        self._speech_ms = 0
        self._silence_ms = 0
        self._eou_checked = False
        self._cached_transcript = ""

    def _start_live_stream(self, initial_frames: list[np.ndarray]) -> None:
        if self._live_stream is not None:
            self._live_stream.close()
            self._live_stream = None
        if not self._use_live_asr:
            return
        assert isinstance(self.rt.asr, TinyASRBackend)
        self._live_stream = self.rt.asr.open_stream()
        if initial_frames:
            upd = self._live_stream.push(np.concatenate(initial_frames))
            if upd.display_text:
                self._emit_json({"type": "user_partial", "text": upd.display_text})

    def interrupt(self) -> None:
        if self._speaking.is_set() or (self._resp_thread is not None and self._resp_thread.is_alive()):
            self._cancel.set()
            self._speaking.clear()
            self._emit_json({"type": "clear_audio"})
            self._emit_json({"type": "state", "state": "listening"})

    def reset_memory(self) -> None:
        self.interrupt()
        with self._history_lock:
            self._history.clear()
        self._emit_json({"type": "info", "message": "Memoria azzerata."})

    def speak_notification(self, message: str) -> None:
        self._emit_json({"type": "info", "message": message})
        if self._speaking.is_set() or (self._resp_thread is not None and self._resp_thread.is_alive()):
            return
        threading.Thread(target=self._speak_direct, args=(message,), daemon=True).start()

    def _speak_direct(self, text: str) -> None:
        self._cancel.clear()
        self._speaking.set()
        self._sentence_seq += 1
        sid = self._sentence_seq
        self._emit_json({"type": "state", "state": "speaking"})
        self._emit_json({"type": "agent_sentence_start", "sentence_id": sid, "text": text})
        try:
            for chunk, words in self.rt.tts.infer_stream_with_words(text):
                if self._cancel.is_set() or self._stop.is_set():
                    break
                if words:
                    self._emit_json(
                        {
                            "type": "words",
                            "sentence_id": sid,
                            "words": [{"text": w.text, "start": w.start, "end": w.end} for w in words],
                        }
                    )
                if len(chunk) > 0:
                    self._emit_audio(chunk)
        finally:
            self._emit_json({"type": "audio_end", "sentence_id": sid})
            self._speaking.clear()
            if not self._cancel.is_set():
                self._emit_json({"type": "state", "state": "idle"})

    def _try_local_command(self, text: str) -> str | None:
        norm = re.sub(r"[^\w\sàèéìòù]", " ", text.lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        if any(p in norm for p in ("dimentica la conversazione", "resetta la conversazione", "nuova conversazione")):
            with self._history_lock:
                self._history.clear()
            return "Fatto! Ho azzerato la conversazione, ripartiamo pure da capo."
        if self.rt.wake_word is not None and any(
            p in norm for p in ("vai in standby", "torna in standby", "metti in standby", "riposati", "buonanotte")
        ):
            self._standby_requested.set()
            return "Va bene, torno in standby. Chiamami quando hai bisogno!"
        m = re.search(
            r"(?:cambia\s+(?:la\s+)?voce\s+(?:in|con)|usa\s+(?:la\s+)?voce\s+(?:di\s+)?|passa\s+alla\s+voce\s+(?:di\s+)?)(\w+)",
            norm,
        )
        if m:
            req = m.group(1)
            switched = self.rt.tts.switch_voice(req)
            if switched:
                self._emit_json({"type": "config_updated", "voice": switched})
                return f"Ecco fatto! Adesso sto parlando con la voce di {switched}. Come ti sembra?"
            return f"Non ho trovato la voce {req}."
        return None

    def trigger_text_turn(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if not self._awake:
            self._awake = True
            self._last_activity = time.monotonic()
        self.interrupt()
        self._emit_json({"type": "user_final", "text": text, "asr_ms": 0, "eou_ms": 0})
        self._start_response(text)

    def _start_response(self, user_text: str) -> None:
        if self._resp_thread is not None and self._resp_thread.is_alive():
            self._cancel.set()
            self._resp_thread.join(timeout=1.0)
        self._resp_thread = threading.Thread(target=self._respond, args=(user_text,), daemon=True)
        self._resp_thread.start()

    def _respond(self, user_text: str) -> None:
        self._cancel.clear()
        local_reply = self._try_local_command(user_text)
        if local_reply is not None:
            self._speak_direct(local_reply)
            return

        if self.rt.cfg.auto_language:
            detected = detect_language(user_text, fallback=self._current_language)
            if detected != self._current_language:
                self._current_language = detected
                switched = self.rt.tts.set_language(detected)
                label = LANGUAGE_LABELS.get(detected, detected)
                self._emit_json({"type": "info", "message": f"Lingua rilevata: {label} ({detected})"})
                if switched:
                    self._emit_json({"type": "config_updated", "voice": switched})

        with self._history_lock:
            self._history.append({"role": "user", "content": user_text})
            history_snapshot = list(self._history[-12:])

        self._emit_json({"type": "state", "state": "thinking"})
        t_start = time.perf_counter()
        first_llm_ms: float | None = None
        first_tts_ms: float | None = None
        spoken: list[str] = []
        tool_trace: list[dict[str, Any]] = []
        sentence_q: queue.Queue[str | None] = queue.Queue(maxsize=16)

        def _on_tool(name: str, args: dict[str, Any], result: str) -> None:
            self._emit_json({"type": "tool", "name": name, "args": args, "result": result})

        def _producer() -> None:
            nonlocal first_llm_ms
            try:
                for sent in self.rt.llm.stream_sentences(
                    history_snapshot,
                    cancel_event=self._cancel,
                    tool_trace_out=tool_trace,
                    on_tool_event=_on_tool,
                    language=self._current_language if self.rt.cfg.auto_language else None,
                ):
                    if self._cancel.is_set() or self._stop.is_set():
                        break
                    if first_llm_ms is None:
                        first_llm_ms = (time.perf_counter() - t_start) * 1000
                    spoken.append(sent)
                    sentence_q.put(sent)
            except Exception as exc:
                self._emit_json({"type": "error", "message": f"Errore LLM: {exc}"})
            finally:
                sentence_q.put(None)

        prod = threading.Thread(target=_producer, daemon=True)
        prod.start()

        try:
            while not self._cancel.is_set() and not self._stop.is_set():
                try:
                    sent = sentence_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if sent is None:
                    break

                self._sentence_seq += 1
                sid = self._sentence_seq
                self._emit_json({"type": "agent_sentence_start", "sentence_id": sid, "text": sent})
                try:
                    for chunk, words in self.rt.tts.infer_stream_with_words(sent):
                        if self._cancel.is_set() or self._stop.is_set():
                            break
                        if words:
                            self._emit_json(
                                {
                                    "type": "words",
                                    "sentence_id": sid,
                                    "words": [{"text": w.text, "start": w.start, "end": w.end} for w in words],
                                }
                            )
                        if len(chunk) > 0:
                            if first_tts_ms is None:
                                first_tts_ms = (time.perf_counter() - t_start) * 1000
                                self._speaking.set()
                                self._emit_json({"type": "state", "state": "speaking"})
                            self._emit_audio(chunk)
                except ValueError as exc:
                    if "nothing to say" in str(exc).lower():
                        continue
                    raise
                self._emit_json({"type": "audio_end", "sentence_id": sid})
        finally:
            prod.join(timeout=2.0)
            if tool_trace or spoken:
                with self._history_lock:
                    self._history.extend(tool_trace)
                    if spoken:
                        self._history.append({"role": "assistant", "content": " ".join(spoken)})
            self._speaking.clear()
            if not self._cancel.is_set():
                self._emit_json(
                    {
                        "type": "turn_end",
                        "llm_ms": round(first_llm_ms or 0),
                        "tts_ms": round(first_tts_ms or 0),
                        "full_text": " ".join(spoken),
                    }
                )
                self._emit_json({"type": "state", "state": "idle"})

    def push_pcm_int16(self, data: bytes) -> None:
        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size == 0:
            return
        self._pcm_buf = np.concatenate([self._pcm_buf, samples])
        while len(self._pcm_buf) >= self.FRAME_SAMPLES:
            frame = self._pcm_buf[: self.FRAME_SAMPLES]
            self._pcm_buf = self._pcm_buf[self.FRAME_SAMPLES :]
            self._process_frame(frame)

    def _process_frame(self, frame: np.ndarray) -> None:
        # Modalità standby: consuma solo LiveKit WakeWord ONNX
        if not self._awake and self.rt.wake_word is not None:
            hit = self.rt.wake_word.process_frame(frame)
            if hit is not None:
                print(
                    f"[Wake Word] Rilevato '{hit.name}' (score={hit.score:.2f}) — sessione attiva!",
                    flush=True,
                )
                self.set_standby(False, hit=hit)
            elif getattr(self.rt.wake_word, "last_score", 0.0) >= 0.20:
                print(
                    f"[Wake Word] score={self.rt.wake_word.last_score:.2f} "
                    f"(soglia={self.rt.wake_word.threshold:.2f})",
                    flush=True,
                )
            return

        prob = self.rt.vad.speech_prob(frame)
        busy = self._speaking.is_set() or (self._resp_thread is not None and self._resp_thread.is_alive())

        if self.rt.wake_word is not None:
            if busy or self._in_speech:
                self._last_activity = time.monotonic()
            elif self._standby_requested.is_set():
                self._standby_requested.clear()
                self.set_standby(True)
                return
            elif (
                self.rt.cfg.wake_timeout_s > 0
                and (time.monotonic() - self._last_activity) >= self.rt.cfg.wake_timeout_s
            ):
                self.set_standby(True)
                return

        if busy:
            if prob >= self.rt.cfg.barge_in_threshold:
                self._barge_in_ms += self.FRAME_MS
                self._pre_roll.append(frame)
                if self._barge_in_ms >= self.rt.cfg.barge_in_ms:
                    self.interrupt()
                    self._in_speech = True
                    self._speech_frames = list(self._pre_roll)
                    self._speech_ms = self._barge_in_ms
                    self._silence_ms = 0
                    self._barge_in_ms = 0
                    self._eou_checked = False
                    self._cached_transcript = ""
                    self._start_live_stream(self._speech_frames)
            else:
                self._barge_in_ms = 0
                self._pre_roll.append(frame)
            return

        if not self._in_speech:
            self._pre_roll.append(frame)
            if prob >= self.rt.cfg.vad_threshold:
                self._in_speech = True
                self._speech_frames = list(self._pre_roll)
                self._speech_ms = self.FRAME_MS
                self._silence_ms = 0
                self._eou_checked = False
                self._cached_transcript = ""
                self._emit_json({"type": "state", "state": "listening"})
                self._start_live_stream(self._speech_frames)
            return

        self._speech_frames.append(frame)
        tiny_eou: float | None = None
        if self._live_stream is not None:
            upd = self._live_stream.push(frame)
            tiny_eou = upd.eou_prob
            if upd.changed and upd.display_text:
                self._emit_json({"type": "user_partial", "text": upd.display_text})

        if prob >= self.rt.cfg.vad_threshold:
            self._speech_ms += self.FRAME_MS
            self._silence_ms = 0
            self._eou_checked = False
            self._cached_transcript = ""
            return

        self._silence_ms += self.FRAME_MS
        if self._speech_ms < 250 and self._silence_ms >= 300:
            self._reset_utterance()
            self._emit_json({"type": "state", "state": "idle"})
            return

        # TinyASR EOU nativo quando LiveKit è disabilitato
        if (
            self._live_stream is not None
            and self.rt.turn_detector is None
            and self._silence_ms >= self.rt.cfg.short_silence_ms
            and tiny_eou is not None
            and tiny_eou >= 0.5
        ):
            t0 = time.perf_counter()
            text = self._live_stream.finish()
            asr_ms = (time.perf_counter() - t0) * 1000
            self._live_stream = None
            self._reset_utterance()
            if text:
                self._emit_json({"type": "user_final", "text": text, "asr_ms": round(asr_ms), "eou_ms": 0})
                self._start_response(text)
            else:
                self._emit_json({"type": "state", "state": "idle"})
            return

        # LiveKit EOU
        if (
            self.rt.turn_detector is not None
            and not self._eou_checked
            and self._silence_ms >= self.rt.cfg.short_silence_ms
        ):
            self._eou_checked = True
            if self._live_stream is not None:
                self._cached_transcript = self._live_stream.display_text
                asr_ms = 0.0
            else:
                t0 = time.perf_counter()
                self._cached_transcript = self.rt.asr.transcribe(np.concatenate(self._speech_frames))
                asr_ms = (time.perf_counter() - t0) * 1000

            if not self._cached_transcript:
                self._reset_utterance()
                self._emit_json({"type": "state", "state": "idle"})
                return

            with self._history_lock:
                hist = list(self._history[-6:])
            t_eou = time.perf_counter()
            pred = self.rt.turn_detector.predict(hist, self._cached_transcript, language=self.rt.cfg.language)
            eou_ms = (time.perf_counter() - t_eou) * 1000

            if pred.is_end_of_turn:
                if self._live_stream is not None:
                    t0 = time.perf_counter()
                    self._cached_transcript = self._live_stream.finish() or self._cached_transcript
                    asr_ms = (time.perf_counter() - t0) * 1000
                    self._live_stream = None
                text = self._cached_transcript
                self._reset_utterance()
                self._emit_json(
                    {"type": "user_final", "text": text, "asr_ms": round(asr_ms), "eou_ms": round(eou_ms)}
                )
                self._start_response(text)
            return

        max_silence = (
            self.rt.cfg.long_silence_ms
            if (self.rt.turn_detector is not None or self._live_stream is not None)
            else self.rt.cfg.short_silence_ms + 250
        )
        if self._silence_ms >= max_silence:
            if self._live_stream is not None:
                t0 = time.perf_counter()
                text = self._live_stream.finish()
                asr_ms = (time.perf_counter() - t0) * 1000
                self._live_stream = None
            elif self._cached_transcript:
                text = self._cached_transcript
                asr_ms = 0.0
            else:
                t0 = time.perf_counter()
                text = self.rt.asr.transcribe(np.concatenate(self._speech_frames))
                asr_ms = (time.perf_counter() - t0) * 1000

            self._reset_utterance()
            if text:
                self._emit_json({"type": "user_final", "text": text, "asr_ms": round(asr_ms), "eou_ms": 0})
                self._start_response(text)
            else:
                self._emit_json({"type": "state", "state": "idle"})

    def close(self) -> None:
        self._stop.set()
        self._cancel.set()
        self._reset_utterance()
        if self.rt._active_notify == self.speak_notification:
            self.rt._active_notify = None


def create_app(cfg: WebAgentConfig) -> FastAPI:
    app = FastAPI(title="NeuTTS Voice Mode")
    runtime = SharedVoiceRuntime(cfg)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return (WEB_DIR / "index.html").read_text(encoding="utf-8")

    @app.get("/api/meta")
    async def meta() -> dict[str, Any]:
        return {
            "asr": runtime.asr.label,
            "tts": runtime.tts.speaker_label,
            "sample_rate": runtime.tts.sample_rate,
            "model": runtime.llm.model,
            "voice": runtime.tts.speaker_label.split(":", 1)[-1],
            "voices": runtime.available_voices(),
            "models": runtime.available_models(),
            "wake_word": runtime.wake_word.name if runtime.wake_word else None,
            "can_clone": isinstance(runtime.tts, NeuTTSBackend),
        }

    @app.post("/api/voices/clone")
    async def clone_voice_endpoint(req: CloneVoiceRequest) -> dict[str, Any]:
        if not isinstance(runtime.tts, NeuTTSBackend):
            raise HTTPException(status_code=400, detail="Voice cloning disponibile solo con NeuTTS Mini 1.")
        safe = "".join(ch for ch in req.name.strip().lower() if ch.isalnum() or ch in ("_", "-"))
        if not safe:
            raise HTTPException(status_code=400, detail="Inserisci un nome voce valido (lettere/numeri).")
        try:
            pcm_bytes = base64.b64decode(req.pcm16_b64)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Audio base64 non valido: {exc}") from exc
        if len(pcm_bytes) < 16_000:
            raise HTTPException(status_code=400, detail="Registrazione troppo breve (minimo ~1 secondo).")

        def _do_clone() -> tuple[str, str]:
            voices_dir = Path("output/voices")
            voices_dir.mkdir(parents=True, exist_ok=True)
            wav_path = voices_dir / f"{safe}.wav"
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(req.sample_rate)
                wf.writeframes(pcm_bytes)

            transcript = req.transcript.strip()
            if not transcript:
                samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                if req.sample_rate != 16_000:
                    n_out = int(round(len(samples) * 16_000 / req.sample_rate))
                    samples = np.interp(
                        np.linspace(0.0, 1.0, n_out, endpoint=False),
                        np.linspace(0.0, 1.0, len(samples), endpoint=False),
                        samples,
                    ).astype(np.float32)
                transcript = runtime.asr.transcribe(samples).strip()
            if not transcript:
                raise ValueError("Trascrizione automatica vuota: riprova parlando più chiaramente o inserisci il testo.")
            assert isinstance(runtime.tts, NeuTTSBackend)
            cloned = runtime.tts.clone_voice(
                name=safe,
                audio_wav=wav_path,
                transcript=transcript,
                language=req.language,
                voices_dir=voices_dir,
            )
            return cloned, transcript

        try:
            voice_name, transcript = await asyncio.to_thread(_do_clone)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "ok": True,
            "voice": voice_name,
            "transcript": transcript,
            "voices": runtime.available_voices(),
        }

    @app.websocket("/ws/voice")
    async def ws_voice(ws: WebSocket) -> None:
        await ws.accept()
        loop = asyncio.get_running_loop()
        session = WebVoiceSession(runtime, ws, loop)
        if session.in_standby:
            await ws.send_text(json.dumps({"type": "state", "state": "standby"}))
        try:
            while True:
                msg = await ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    session.push_pcm_int16(msg["bytes"])
                elif msg.get("text") is not None:
                    data = json.loads(msg["text"])
                    kind = data.get("type")
                    if kind == "interrupt":
                        session.interrupt()
                    elif kind == "reset":
                        session.reset_memory()
                    elif kind == "set_standby":
                        session.set_standby(bool(data.get("standby", True)))
                    elif kind == "text":
                        session.trigger_text_turn(str(data.get("text", "")))
                    elif kind == "config":
                        if "voice" in data:
                            switched = runtime.tts.switch_voice(str(data["voice"]))
                            if switched:
                                await ws.send_text(
                                    json.dumps({"type": "config_updated", "voice": switched})
                                )
                        if "model" in data:
                            runtime.llm.model = str(data["model"])
                            await ws.send_text(
                                json.dumps({"type": "config_updated", "model": runtime.llm.model})
                            )
        except WebSocketDisconnect:
            pass
        finally:
            session.close()

    @app.on_event("shutdown")
    async def shutdown() -> None:
        runtime.close()

    return app
