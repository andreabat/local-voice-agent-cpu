"""Orchestratore full-duplex: Mic (16 kHz) -> Silero VAD -> Parakeet ASR -> LiveKit EOU -> Ollama -> NeuTTS Mini 1."""

from __future__ import annotations

import collections
import json
import queue
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sounddevice as sd

from .asr import ASRBackend, ItalianASR, TinyASRBackend, TinyASRStreamSession
from .language import LANGUAGE_LABELS, detect_language
from .llm import create_llm_client
from .tools import LocalToolbox
from .tts import KokoroTTSBackend, NeuTTSBackend, TTSBackend
from .turn_detector import LiveKitTurnDetector
from .vad import StreamingSileroVAD
from .wakeword import LiveKitWakeWord, make_wake_chime


@dataclass
class AgentConfig:
    model: str = "qwen3:8b"
    llm_api: str = "ollama"
    ollama_url: str = "http://localhost:11434"
    api_key: str | None = None
    asr_engine: str = "parakeet"
    tts_engine: str = "neutts"
    speaker: str = "giulia"
    speed: float = 1.0
    language: str = "it"
    voice_file: Path | None = None
    voice_transcript: str | None = None
    use_turn_detector: bool = True
    enable_tools: bool = True
    session: str | None = None
    barge_in: bool = True
    vad_threshold: float = 0.50
    barge_in_threshold: float = 0.65
    barge_in_ms: int = 250
    short_silence_ms: int = 350
    long_silence_ms: int = 1600
    min_speech_ms: int = 250
    input_device: int | str | None = None
    output_device: int | str | None = None
    wake_word: str | None = None
    wake_threshold: float = 0.50
    wake_timeout_s: float = 30.0
    auto_language: bool = False
    mcp_config: Path | None = None
    docs_dir: Path | None = None


class FullDuplexVoiceAgent:
    """Agente vocale full-duplex con barge-in e turn-detection semantico."""

    MIC_SR = StreamingSileroVAD.SAMPLE_RATE  # 16_000
    FRAME_SAMPLES = StreamingSileroVAD.FRAME_SAMPLES  # 512 (32 ms)
    FRAME_MS = 32

    def __init__(self, config: AgentConfig) -> None:
        self.cfg = config
        self._stop_event = threading.Event()
        self._cancel_response = threading.Event()
        self._speaking_event = threading.Event()
        self._standby_requested = threading.Event()
        self._current_language = config.language

        self._mic_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._audio_out_queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=64)
        self._utterance_queue: queue.Queue[str | None] = queue.Queue(maxsize=4)

        self._history: list[dict] = []
        self._history_lock = threading.Lock()
        self._session_path = (
            Path("output/sessions") / f"{config.session}.json" if config.session else None
        )
        if self._session_path is not None and self._session_path.is_file():
            try:
                self._history = json.loads(self._session_path.read_text(encoding="utf-8"))
                print(f"Sessione '{config.session}' caricata ({len(self._history)} messaggi).")
            except Exception as exc:
                print(f"[Avviso] Impossibile caricare sessione {self._session_path}: {exc}")
        self._response_thread: threading.Thread | None = None

        print("Caricamento modelli locali su CPU...")
        t0 = time.perf_counter()
        self.vad = StreamingSileroVAD()
        print("  [1/5] Silero VAD ONNX pronto")
        self.asr: ASRBackend
        if config.asr_engine == "tinyasr":
            self.asr = TinyASRBackend(language=config.language)
        else:
            self.asr = ItalianASR()
        print(f"  [2/5] ASR {self.asr.label} pronto")
        self.turn_detector = LiveKitTurnDetector() if config.use_turn_detector else None
        if self.turn_detector is not None:
            print("  [3/4] LiveKit Turn Detector (v0.4.1-intl ONNX INT8) pronto")
        else:
            print("  [3/4] LiveKit Turn Detector disabilitato (modalità solo VAD)")
        self.tts: TTSBackend
        if config.tts_engine == "kokoro":
            self.tts = KokoroTTSBackend(
                language=config.language,
                speaker=config.speaker,
                speed=config.speed,
            )
        else:
            self.tts = NeuTTSBackend(
                language=config.language,
                speaker=config.speaker,
                voice_file=config.voice_file,
                voice_transcript=config.voice_transcript,
            )
        self.tts.warmup()
        print(f"  [4/5] TTS {self.tts.speaker_label} pronto")
        self.toolbox = (
            LocalToolbox(
                on_timer_fire=self._speak_notification,
                mcp_config=config.mcp_config,
                docs_dir=config.docs_dir,
            )
            if config.enable_tools
            else None
        )
        self.llm = create_llm_client(
            api=config.llm_api,
            model=config.model,
            base_url=config.ollama_url,
            api_key=config.api_key,
            toolbox=self.toolbox,
        )
        self.llm.warmup()
        print(f"  [5/5] LLM {config.llm_api} ({config.model}) pronto")
        self.wake_word: LiveKitWakeWord | None = None
        if config.wake_word:
            self.wake_word = LiveKitWakeWord(
                model_spec=config.wake_word,
                threshold=config.wake_threshold,
            )
            print(
                f"  [Wake] {self.wake_word.label} pronto "
                f"(soglia={self.wake_word.threshold:.2f}, timeout={config.wake_timeout_s:.0f}s)"
            )
        print(f"Tutti i modelli caricati in {time.perf_counter() - t0:.1f} s.\n")

    def close(self) -> None:
        self._stop_event.set()
        self._cancel_response.set()
        self._flush_audio_out()
        if self.toolbox is not None:
            self.toolbox.close()
        self.asr.close()
        self.llm.close()
        self.tts.close()

    def _speak_notification(self, message: str) -> None:
        """Pronuncia una notifica (es. timer scaduto) senza interrompere eventuali risposte attive."""
        print(f"\n[Notifica] {message}\n", flush=True)
        if self._speaking_event.is_set() or (
            self._response_thread is not None and self._response_thread.is_alive()
        ):
            return
        self._cancel_response.clear()
        try:
            for chunk in self.tts.infer_stream(message):
                if self._cancel_response.is_set() or self._stop_event.is_set():
                    break
                if len(chunk) > 0:
                    self._speaking_event.set()
                    self._audio_out_queue.put(chunk)
        finally:
            if not self._cancel_response.is_set():
                self._audio_out_queue.put(None)

    def _flush_audio_out(self) -> None:
        while True:
            try:
                self._audio_out_queue.get_nowait()
            except queue.Empty:
                break

    def _interrupt_agent(self) -> None:
        if self._speaking_event.is_set() or (
            self._response_thread is not None and self._response_thread.is_alive()
        ):
            print("\n[Barge-in] Interruzione rilevata, passo all'ascolto...")
            self._cancel_response.set()
            self._flush_audio_out()
            self._speaking_event.clear()

    def _save_session(self) -> None:
        if self._session_path is None:
            return
        self._session_path.parent.mkdir(parents=True, exist_ok=True)
        with self._history_lock:
            self._session_path.write_text(
                json.dumps(self._history[-40:], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _try_local_voice_command(self, text: str) -> str | None:
        """Gestisce comandi vocali rapidi a 0 ms (cambio voce, reset memoria)."""
        norm = re.sub(r"[^\w\sàèéìòù]", " ", text.lower())
        norm = re.sub(r"\s+", " ", norm).strip()

        if any(
            phrase in norm
            for phrase in (
                "dimentica la conversazione",
                "resetta la conversazione",
                "nuova conversazione",
                "cancella la memoria",
                "azzera la conversazione",
            )
        ):
            with self._history_lock:
                self._history.clear()
            self._save_session()
            return "Fatto! Ho azzerato la conversazione, ripartiamo pure da capo."

        if self.wake_word is not None and any(
            phrase in norm
            for phrase in (
                "vai in standby",
                "torna in standby",
                "metti in standby",
                "riposati",
                "buonanotte",
            )
        ):
            self._standby_requested.set()
            return "Va bene, torno in standby. Chiamami quando hai bisogno!"

        m = re.search(r"(?:cambia\s+(?:la\s+)?voce\s+(?:in|con)|usa\s+(?:la\s+)?voce\s+(?:di\s+)?|passa\s+alla\s+voce\s+(?:di\s+)?)(\w+)", norm)
        if m:
            requested = m.group(1)
            switched = self.tts.switch_voice(requested)
            if switched is not None:
                return f"Ecco fatto! Adesso sto parlando con la voce di {switched}. Come ti sembra?"
            avail = sorted(p.stem for p in Path("output/voices").glob("*.mtv")) if Path("output/voices").is_dir() else []
            extra = f" Ho disponibili: {', '.join(avail)}." if avail else ""
            return f"Non ho trovato la voce {requested}.{extra}"

        return None

    @staticmethod
    def _apply_fade(samples: np.ndarray, fade_in: bool = False, fade_out: bool = False, fade_samples: int = 240) -> np.ndarray:
        """Applica un fade lineare di ~10 ms (240 campioni @ 24 kHz) per evitare click audio."""
        if len(samples) == 0:
            return samples
        out = samples.copy()
        n = min(fade_samples, len(out))
        if fade_in and n > 1:
            out[:n] *= np.linspace(0.0, 1.0, n, dtype=np.float32)
        if fade_out and n > 1:
            out[-n:] *= np.linspace(1.0, 0.0, n, dtype=np.float32)
        return out

    def _playback_worker(self) -> None:
        with sd.OutputStream(
            samplerate=self.tts.sample_rate,
            channels=1,
            dtype="float32",
            device=self.cfg.output_device,
            blocksize=1024,
        ) as stream:
            first_of_utterance = True
            while not self._stop_event.is_set():
                try:
                    chunk = self._audio_out_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if chunk is None:
                    self._speaking_event.clear()
                    first_of_utterance = True
                    continue
                if self._cancel_response.is_set():
                    self._flush_audio_out()
                    self._speaking_event.clear()
                    first_of_utterance = True
                    continue
                self._speaking_event.set()
                if first_of_utterance:
                    chunk = self._apply_fade(chunk, fade_in=True)
                    first_of_utterance = False
                # Scrive a piccoli blocchi con fade-out morbido (10 ms) in caso di barge-in
                step = 1024
                for i in range(0, len(chunk), step):
                    block = chunk[i : i + step]
                    if self._cancel_response.is_set() or self._stop_event.is_set():
                        tail = self._apply_fade(block[:240], fade_out=True)
                        if len(tail) > 0:
                            stream.write(tail.reshape(-1, 1))
                        self._flush_audio_out()
                        self._speaking_event.clear()
                        first_of_utterance = True
                        break
                    stream.write(block.reshape(-1, 1))

    def _respond(self, user_text: str) -> None:
        """Pipeline parallela LLM -> coda frasi -> TTS -> coda audio (zero pause tra frasi)."""
        self._cancel_response.clear()

        # Comandi vocali istantanei (cambio voce, reset conversazione)
        local_reply = self._try_local_voice_command(user_text)
        if local_reply is not None:
            print(f"Agente [comando]: {local_reply}\n", flush=True)
            try:
                for audio_chunk in self.tts.infer_stream(local_reply):
                    if self._cancel_response.is_set() or self._stop_event.is_set():
                        break
                    if len(audio_chunk) > 0:
                        self._speaking_event.set()
                        self._audio_out_queue.put(audio_chunk)
            finally:
                if not self._cancel_response.is_set():
                    self._audio_out_queue.put(None)
            return

        # Auto-switch multilingua (IT / EN / ES / PT)
        if self.cfg.auto_language:
            detected = detect_language(user_text, fallback=self._current_language)
            if detected != self._current_language:
                self._current_language = detected
                switched_voice = self.tts.set_language(detected)
                label = LANGUAGE_LABELS.get(detected, detected)
                extra = f" -> voce {switched_voice}" if switched_voice else ""
                print(f"  [Lingua] Switch automatico: {label} ({detected}){extra}", flush=True)

        with self._history_lock:
            self._history.append({"role": "user", "content": user_text})
            history_snapshot = list(self._history[-12:])

        t_start = time.perf_counter()
        first_sentence_time: float | None = None
        first_audio_time: float | None = None
        spoken_sentences: list[str] = []
        tool_trace: list[dict] = []

        sentence_queue: queue.Queue[str | None] = queue.Queue(maxsize=16)
        llm_error: list[Exception] = []

        def _llm_producer() -> None:
            nonlocal first_sentence_time
            try:
                for sentence in self.llm.stream_sentences(
                    history_snapshot,
                    cancel_event=self._cancel_response,
                    tool_trace_out=tool_trace,
                    language=self._current_language if self.cfg.auto_language else None,
                ):
                    if self._cancel_response.is_set() or self._stop_event.is_set():
                        break
                    if first_sentence_time is None:
                        first_sentence_time = (time.perf_counter() - t_start) * 1000
                    print(sentence + " ", end="", flush=True)
                    spoken_sentences.append(sentence)
                    while not self._cancel_response.is_set() and not self._stop_event.is_set():
                        try:
                            sentence_queue.put(sentence, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except Exception as exc:
                llm_error.append(exc)
            finally:
                while True:
                    try:
                        sentence_queue.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        if self._cancel_response.is_set() or self._stop_event.is_set():
                            try:
                                sentence_queue.get_nowait()
                            except queue.Empty:
                                pass

        print(f"Agente ({self.cfg.model}): ", end="", flush=True)
        producer = threading.Thread(target=_llm_producer, name="llm-producer", daemon=True)
        producer.start()

        try:
            while not self._cancel_response.is_set() and not self._stop_event.is_set():
                try:
                    sentence = sentence_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if sentence is None:
                    break
                try:
                    for audio_chunk in self.tts.infer_stream(sentence):
                        if self._cancel_response.is_set() or self._stop_event.is_set():
                            break
                        if len(audio_chunk) == 0:
                            continue
                        if first_audio_time is None:
                            first_audio_time = (time.perf_counter() - t_start) * 1000
                        self._speaking_event.set()
                        self._audio_out_queue.put(audio_chunk)
                except ValueError as exc:
                    if "nothing to say" in str(exc).lower():
                        continue
                    raise
        except Exception as exc:
            print(f"\n[Errore TTS] {exc}")
        finally:
            producer.join(timeout=2.0)
            if llm_error:
                print(f"\n[Errore LLM] {llm_error[0]}")
            if not self._cancel_response.is_set():
                self._audio_out_queue.put(None)
            if tool_trace or spoken_sentences:
                with self._history_lock:
                    self._history.extend(tool_trace)
                    if spoken_sentences:
                        self._history.append(
                            {"role": "assistant", "content": " ".join(spoken_sentences)}
                        )
                self._save_session()
            if first_audio_time is not None:
                print(
                    f"\n  [latenza: prima frase LLM={first_sentence_time:.0f} ms | primo audio TTS={first_audio_time:.0f} ms]\n"
                )
            else:
                print()

    def _start_response(self, user_text: str) -> None:
        # Interrompe eventuale turno precedente ancora attivo
        if self._response_thread is not None and self._response_thread.is_alive():
            self._cancel_response.set()
            self._flush_audio_out()
            self._response_thread.join(timeout=1.0)

        self._response_thread = threading.Thread(
            target=self._respond,
            args=(user_text,),
            name="agent-response",
            daemon=True,
        )
        self._response_thread.start()

    def _mic_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if status:
            pass
        try:
            self._mic_queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def run(self) -> None:
        """Avvia il loop full-duplex (Ctrl+C per uscire)."""
        playback_thread = threading.Thread(
            target=self._playback_worker, name="audio-playback", daemon=True
        )
        playback_thread.start()

        pre_roll_frames = 10  # ~320 ms di pre-buffer prima del trigger VAD
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=pre_roll_frames)
        speech_frames: list[np.ndarray] = []
        live_stream: TinyASRStreamSession | None = None
        use_live_asr = isinstance(self.asr, TinyASRBackend)

        in_speech = False
        speech_ms = 0
        silence_ms = 0
        barge_in_ms = 0
        eou_checked_for_pause = False
        cached_transcript = ""
        live_printed = False

        def _clear_live_line() -> None:
            nonlocal live_printed
            if live_printed:
                print("\r\033[K", end="", flush=True)
                live_printed = False

        def _start_live_stream(initial_frames: list[np.ndarray]) -> None:
            nonlocal live_stream, live_printed
            if live_stream is not None:
                live_stream.close()
                live_stream = None
            if not use_live_asr:
                return
            assert isinstance(self.asr, TinyASRBackend)
            live_stream = self.asr.open_stream()
            if initial_frames:
                upd = live_stream.push(np.concatenate(initial_frames))
                if upd.display_text:
                    print(f"\r\033[KTu (live): {upd.display_text}", end="", flush=True)
                    live_printed = True

        def _reset_utterance() -> None:
            nonlocal in_speech, speech_ms, silence_ms, eou_checked_for_pause, cached_transcript, live_stream
            _clear_live_line()
            if live_stream is not None:
                live_stream.close()
                live_stream = None
            in_speech = False
            speech_frames.clear()
            speech_ms = 0
            silence_ms = 0
            eou_checked_for_pause = False
            cached_transcript = ""

        print("=== Agente vocale full-duplex attivo ===")
        asr_mode = f"{self.asr.label} (streaming live)" if use_live_asr else self.asr.label
        wake_mode = self.wake_word.name if self.wake_word else "OFF (sempre attivo)"
        print(
            f"ASR: {asr_mode} | TTS: {self.tts.speaker_label} | LLM: {self.cfg.model} | "
            f"Barge-in: {'ON' if self.cfg.barge_in else 'OFF'} | "
            f"Turn Detector: {'LiveKit' if self.turn_detector else ('TinyASR EOU' if use_live_asr else 'Solo VAD')} | "
            f"Wake Word: {wake_mode}"
        )
        if self.cfg.barge_in:
            print("Suggerimento: usa le cuffie per evitare che il microfono capti l'audio dell'agente.")

        awake = self.wake_word is None
        last_activity = time.monotonic()
        wake_chime = make_wake_chime(self.tts.sample_rate) if self.wake_word is not None else None
        if awake:
            print("Parla in italiano... (Ctrl+C per terminare)\n")
        else:
            assert self.wake_word is not None
            print(
                f"[Standby] Pronuncia '{self.wake_word.name.replace('_', ' ')}' per attivare "
                "(Ctrl+C per terminare)\n"
            )

        try:
            with sd.InputStream(
                samplerate=self.MIC_SR,
                channels=1,
                dtype="float32",
                blocksize=self.FRAME_SAMPLES,
                device=self.cfg.input_device,
                callback=self._mic_callback,
            ):
                while not self._stop_event.is_set():
                    try:
                        frame = self._mic_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue

                    # Modalità standby: consuma solo LiveKit WakeWord ONNX (~0% CPU)
                    if not awake and self.wake_word is not None:
                        hit = self.wake_word.process_frame(frame)
                        if hit is not None:
                            print(
                                f"\n[Wake Word] Rilevato '{hit.name}' (score={hit.score:.2f}) — in ascolto!",
                                flush=True,
                            )
                            self._standby_requested.clear()
                            self.vad.reset()
                            pre_roll.clear()
                            if wake_chime is not None:
                                self._cancel_response.clear()
                                self._audio_out_queue.put(wake_chime)
                                self._audio_out_queue.put(None)
                            awake = True
                            last_activity = time.monotonic()
                        continue

                    prob = self.vad.speech_prob(frame)
                    agent_busy = self._speaking_event.is_set() or (
                        self._response_thread is not None and self._response_thread.is_alive()
                    )

                    if self.wake_word is not None:
                        if agent_busy or in_speech:
                            last_activity = time.monotonic()
                        elif self._standby_requested.is_set():
                            self._standby_requested.clear()
                            awake = False
                            self.wake_word.reset()
                            print(
                                f"\n[Standby] In ascolto per '{self.wake_word.name.replace('_', ' ')}'...\n",
                                flush=True,
                            )
                            continue
                        elif (
                            self.cfg.wake_timeout_s > 0
                            and (time.monotonic() - last_activity) >= self.cfg.wake_timeout_s
                        ):
                            awake = False
                            self.wake_word.reset()
                            print(
                                f"\n[Standby] Nessuna attività per {self.cfg.wake_timeout_s:.0f}s — "
                                f"in ascolto per '{self.wake_word.name.replace('_', ' ')}'...\n",
                                flush=True,
                            )
                            continue

                    # Gestione Barge-in mentre l'agente sta parlando/generando
                    if agent_busy:
                        if not self.cfg.barge_in:
                            pre_roll.append(frame)
                            continue
                        if prob >= self.cfg.barge_in_threshold:
                            barge_in_ms += self.FRAME_MS
                            pre_roll.append(frame)
                            if barge_in_ms >= self.cfg.barge_in_ms:
                                self._interrupt_agent()
                                in_speech = True
                                speech_frames = list(pre_roll)
                                speech_ms = barge_in_ms
                                silence_ms = 0
                                barge_in_ms = 0
                                eou_checked_for_pause = False
                                cached_transcript = ""
                                _start_live_stream(speech_frames)
                        else:
                            barge_in_ms = 0
                            pre_roll.append(frame)
                        continue

                    # Stato ascolto normale
                    if not in_speech:
                        pre_roll.append(frame)
                        if prob >= self.cfg.vad_threshold:
                            in_speech = True
                            speech_frames = list(pre_roll)
                            speech_ms = self.FRAME_MS
                            silence_ms = 0
                            eou_checked_for_pause = False
                            cached_transcript = ""
                            _start_live_stream(speech_frames)
                        continue

                    # Siamo dentro un turno di parlato dell'utente
                    speech_frames.append(frame)
                    tiny_eou_prob: float | None = None
                    if live_stream is not None:
                        upd = live_stream.push(frame)
                        tiny_eou_prob = upd.eou_prob
                        if upd.changed and upd.display_text:
                            print(f"\r\033[KTu (live): {upd.display_text}", end="", flush=True)
                            live_printed = True

                    if prob >= self.cfg.vad_threshold:
                        speech_ms += self.FRAME_MS
                        silence_ms = 0
                        eou_checked_for_pause = False
                        cached_transcript = ""
                        continue

                    silence_ms += self.FRAME_MS

                    # Ignora rumori brevissimi sotto min_speech_ms
                    if speech_ms < self.cfg.min_speech_ms and silence_ms >= 300:
                        _reset_utterance()
                        continue

                    # Percorso ultra-rapido: TinyASR streaming con EOU nativo (se LiveKit disabilitato)
                    if (
                        live_stream is not None
                        and self.turn_detector is None
                        and silence_ms >= self.cfg.short_silence_ms
                        and tiny_eou_prob is not None
                        and tiny_eou_prob >= 0.5
                    ):
                        t_fin = time.perf_counter()
                        text = live_stream.finish()
                        fin_ms = (time.perf_counter() - t_fin) * 1000
                        live_stream = None
                        _clear_live_line()
                        _reset_utterance()
                        if text:
                            print(
                                f"Tu: {text}\n"
                                f"  [TinyASR live finish={fin_ms:.0f} ms | TinyASR EOU={tiny_eou_prob:.3f}]"
                            )
                            self._start_response(text)
                        continue

                    # Fase 1: pausa breve -> trascrivi (o leggi testo live) e chiedi a LiveKit Turn Detector
                    if (
                        self.turn_detector is not None
                        and not eou_checked_for_pause
                        and silence_ms >= self.cfg.short_silence_ms
                    ):
                        eou_checked_for_pause = True
                        if live_stream is not None:
                            cached_transcript = live_stream.display_text
                            asr_ms = 0.0
                        else:
                            audio = np.concatenate(speech_frames)
                            t_asr = time.perf_counter()
                            cached_transcript = self.asr.transcribe(audio)
                            asr_ms = (time.perf_counter() - t_asr) * 1000

                        if not cached_transcript:
                            _reset_utterance()
                            continue

                        with self._history_lock:
                            hist = list(self._history[-6:])
                        t_eou = time.perf_counter()
                        pred = self.turn_detector.predict(
                            hist, cached_transcript, language=self.cfg.language
                        )
                        eou_ms = (time.perf_counter() - t_eou) * 1000

                        if pred.is_end_of_turn:
                            if live_stream is not None:
                                t_fin = time.perf_counter()
                                cached_transcript = live_stream.finish() or cached_transcript
                                asr_ms = (time.perf_counter() - t_fin) * 1000
                                live_stream = None
                            _clear_live_line()
                            print(
                                f"Tu: {cached_transcript}\n"
                                f"  [ASR={asr_ms:.0f} ms | LiveKit EOU={pred.probability:.4f} >= {pred.threshold:.4f} ({eou_ms:.0f} ms)]"
                            )
                            _reset_utterance()
                            self._start_response(cached_transcript)
                        else:
                            _clear_live_line()
                            print(
                                f"  [Pausa rilevata: \"{cached_transcript}\" | EOU={pred.probability:.4f} < {pred.threshold:.4f} -> attendo...]"
                            )
                        continue

                    # Fase 2: silenzio lungo (o modalità solo VAD) -> chiudi comunque il turno
                    max_silence = (
                        self.cfg.long_silence_ms
                        if (self.turn_detector is not None or live_stream is not None)
                        else self.cfg.short_silence_ms + 250
                    )
                    if silence_ms >= max_silence:
                        if live_stream is not None:
                            t_fin = time.perf_counter()
                            text = live_stream.finish()
                            asr_ms = (time.perf_counter() - t_fin) * 1000
                            live_stream = None
                        elif cached_transcript:
                            text = cached_transcript
                            asr_ms = 0.0
                        else:
                            audio = np.concatenate(speech_frames)
                            t_asr = time.perf_counter()
                            text = self.asr.transcribe(audio)
                            asr_ms = (time.perf_counter() - t_asr) * 1000

                        _reset_utterance()

                        if text:
                            extra = f" [ASR={asr_ms:.0f} ms]" if asr_ms > 0 else " [timeout silenzio]"
                            print(f"Tu: {text}{extra}")
                            self._start_response(text)
        except KeyboardInterrupt:
            _clear_live_line()
            print("\nChiusura agente vocale...")
        finally:
            if live_stream is not None:
                live_stream.close()
            self.close()
            playback_thread.join(timeout=1.0)
