"""Benchmark riproducibile su CPU per tutti i componenti della pipeline vocale locale."""

from __future__ import annotations

import argparse
import os
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from voice_agent.asr import ItalianASR, TinyASRBackend
from voice_agent.llm import OllamaChat
from voice_agent.tts import KokoroTTSBackend, NeuTTSBackend
from voice_agent.turn_detector import LiveKitTurnDetector
from voice_agent.vad import StreamingSileroVAD
from voice_agent.wakeword import LiveKitWakeWord

TEST_SENTENCE_IT = (
    "Ciao, questo è un test completo della pipeline vocale locale in italiano interamente su CPU."
)
TEST_LLM_PROMPT = "Dimmi in una sola frase breve perché l'Italia è famosa nel mondo."


@dataclass
class BenchRow:
    stage: str
    component: str
    latency: str
    speed: str
    notes: str


def _cpu_model_name() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or platform.machine()


def _resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    n_out = int(round(len(audio) * target_sr / orig_sr))
    return np.interp(
        np.linspace(0.0, 1.0, n_out, endpoint=False),
        np.linspace(0.0, 1.0, len(audio), endpoint=False),
        audio,
    ).astype(np.float32)


def run_benchmarks(models: list[str], runs: int = 3) -> list[BenchRow]:
    rows: list[BenchRow] = []

    # 1) TTS: NeuTTS Mini 1 (genera anche il sample di riferimento per VAD/ASR)
    neutts = NeuTTSBackend(language="it", speaker="giulia", seed=42)
    neutts.warmup()
    ttfa_list: list[float] = []
    tot_list: list[float] = []
    ref_wav_24k = np.zeros(0, dtype=np.float32)
    try:
        for _ in range(runs):
            t0 = time.perf_counter()
            first_ms = None
            chunks: list[np.ndarray] = []
            for ch in neutts.infer_stream(TEST_SENTENCE_IT):
                if len(ch) > 0:
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000
                    chunks.append(ch)
            tot_ms = (time.perf_counter() - t0) * 1000
            ref_wav_24k = np.concatenate(chunks)
            ttfa_list.append(first_ms or tot_ms)
            tot_list.append(tot_ms)
    finally:
        neutts.close()
    ref_dur_s = len(ref_wav_24k) / 24_000
    avg_ttfa = float(np.mean(ttfa_list))
    avg_tot = float(np.mean(tot_list))
    rows.append(
        BenchRow(
            stage="TTS",
            component="NeuTTS Mini 1 (`ggml` CPU)",
            latency=f"TTFA {avg_ttfa:.0f} ms / tot {avg_tot:.0f} ms",
            speed=f"RTF {(avg_tot / 1000) / ref_dur_s:.3f} ({ref_dur_s / (avg_tot / 1000):.1f}x RT)",
            notes=f"{ref_dur_s:.2f}s audio @ 24 kHz + word timestamps",
        )
    )

    # 2) TTS: Kokoro-82M (se i pesi sono in cache o scaricabili)
    try:
        kokoro = KokoroTTSBackend(language="it", speaker="if_sara")
        kokoro.warmup()
        k_ttfa: list[float] = []
        k_tot: list[float] = []
        k_dur_s = 0.0
        try:
            for _ in range(runs):
                t0 = time.perf_counter()
                first_ms = None
                chunks = []
                for ch in kokoro.infer_stream(TEST_SENTENCE_IT):
                    if len(ch) > 0:
                        if first_ms is None:
                            first_ms = (time.perf_counter() - t0) * 1000
                        chunks.append(ch)
                tot_ms = (time.perf_counter() - t0) * 1000
                wav = np.concatenate(chunks)
                k_dur_s = len(wav) / kokoro.sample_rate
                k_ttfa.append(first_ms or tot_ms)
                k_tot.append(tot_ms)
        finally:
            kokoro.close()
        avg_k_ttfa = float(np.mean(k_ttfa))
        avg_k_tot = float(np.mean(k_tot))
        rows.append(
            BenchRow(
                stage="TTS",
                component="Kokoro-82M (ONNX CPU)",
                latency=f"TTFA {avg_k_ttfa:.0f} ms / tot {avg_k_tot:.0f} ms",
                speed=f"RTF {(avg_k_tot / 1000) / k_dur_s:.3f} ({k_dur_s / (avg_k_tot / 1000):.1f}x RT)",
                notes=f"{k_dur_s:.2f}s audio @ 24 kHz (`if_sara`)",
            )
        )
    except Exception as exc:
        rows.append(BenchRow("TTS", "Kokoro-82M (ONNX CPU)", "n/a", "n/a", f"skipped: {exc}"))

    ref_wav_16k = _resample_linear(ref_wav_24k, 24_000, 16_000)

    # 3) Silero VAD (frame-by-frame @ 32 ms)
    vad = StreamingSileroVAD()
    n_frames = len(ref_wav_16k) // 512
    t0 = time.perf_counter()
    for _ in range(runs):
        vad.reset()
        for i in range(0, n_frames * 512, 512):
            vad.speech_prob(ref_wav_16k[i : i + 512])
    vad_ms_per_frame = ((time.perf_counter() - t0) * 1000) / (runs * n_frames)
    rows.append(
        BenchRow(
            stage="VAD",
            component="Silero VAD (ONNX)",
            latency=f"{vad_ms_per_frame:.2f} ms / frame (32 ms)",
            speed=f"{32.0 / max(vad_ms_per_frame, 1e-6):.0f}x RT",
            notes="Stateful 16 kHz mono",
        )
    )

    # 4) LiveKit WakeWord (ONNX)
    try:
        ww = LiveKitWakeWord("hey_jarvis", threshold=0.50)
        t0 = time.perf_counter()
        for _ in range(runs):
            ww.reset()
            for i in range(0, n_frames * 512, 512):
                ww.process_frame(ref_wav_16k[i : i + 512])
        ww_tot_ms = ((time.perf_counter() - t0) * 1000) / runs
        rows.append(
            BenchRow(
                stage="Wake Word",
                component="LiveKit WakeWord (`hey_jarvis` ONNX)",
                latency=f"{ww_tot_ms:.1f} ms / {ref_dur_s:.1f}s audio",
                speed=f"{(ref_dur_s * 1000) / max(ww_tot_ms, 1e-6):.0f}x RT (<1% CPU)",
                notes="7 MB ONNX, standby streaming",
            )
        )
    except Exception as exc:
        rows.append(BenchRow("Wake Word", "LiveKit WakeWord", "n/a", "n/a", f"skipped: {exc}"))

    # 5) ASR: Telegram TinyASR (live streaming)
    try:
        tiny = TinyASRBackend(language="it")
        fin_times: list[float] = []
        tot_times: list[float] = []
        try:
            for _ in range(runs):
                st = tiny.open_stream()
                t0 = time.perf_counter()
                for i in range(0, len(ref_wav_16k), 512):
                    st.push(ref_wav_16k[i : i + 512])
                t_fin = time.perf_counter()
                _ = st.finish()
                fin_times.append((time.perf_counter() - t_fin) * 1000)
                tot_times.append((time.perf_counter() - t0) * 1000)
        finally:
            tiny.close()
        avg_fin = float(np.mean(fin_times))
        avg_tiny_tot = float(np.mean(tot_times))
        rows.append(
            BenchRow(
                stage="ASR",
                component="Telegram TinyASR (Rust INT4, live)",
                latency=f"finish {avg_fin:.0f} ms (stream tot {avg_tiny_tot:.0f} ms)",
                speed=f"RTF {(avg_tiny_tot / 1000) / ref_dur_s:.3f} ({ref_dur_s / (avg_tiny_tot / 1000):.1f}x RT)",
                notes="36 MB `en-es-it-pt.tzf` + native EOU",
            )
        )
    except Exception as exc:
        rows.append(BenchRow("ASR", "Telegram TinyASR", "n/a", "n/a", f"skipped: {exc}"))

    # 6) ASR: NVIDIA Parakeet TDT 0.6B v3 (ONNX INT8)
    parakeet = ItalianASR()
    _ = parakeet.transcribe(ref_wav_16k)  # warmup
    p_times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = parakeet.transcribe(ref_wav_16k)
        p_times.append((time.perf_counter() - t0) * 1000)
    avg_p = float(np.mean(p_times))
    rows.append(
        BenchRow(
            stage="ASR",
            component="NVIDIA Parakeet TDT 0.6B v3 (ONNX INT8)",
            latency=f"{avg_p:.0f} ms (batch)",
            speed=f"RTF {(avg_p / 1000) / ref_dur_s:.3f} ({ref_dur_s / (avg_p / 1000):.1f}x RT)",
            notes="~650 MB ONNX INT8",
        )
    )

    # 7) LiveKit Turn Detector (v0.4.1-intl ONNX INT8)
    td = LiveKitTurnDetector()
    _ = td.predict([], TEST_SENTENCE_IT, language="it")  # warmup
    td_times: list[float] = []
    for _ in range(runs * 2):
        t0 = time.perf_counter()
        _ = td.predict([], TEST_SENTENCE_IT, language="it")
        td_times.append((time.perf_counter() - t0) * 1000)
    avg_td = float(np.mean(td_times))
    rows.append(
        BenchRow(
            stage="Turn Detection",
            component="LiveKit Turn Detector (`v0.4.1-intl` INT8)",
            latency=f"{avg_td:.1f} ms / check",
            speed="semantic EOU",
            notes="Qwen2.5-0.5B ONNX INT8",
        )
    )

    # 8) Ollama LLMs (streaming first sentence)
    for model in models:
        llm = OllamaChat(model=model, toolbox=None)
        try:
            llm.warmup()
            fs_times: list[float] = []
            tot_llm: list[float] = []
            for _ in range(max(1, runs - 1)):
                t0 = time.perf_counter()
                first_ms = None
                for _sent in llm.stream_sentences([{"role": "user", "content": TEST_LLM_PROMPT}]):
                    if first_ms is None:
                        first_ms = (time.perf_counter() - t0) * 1000
                tot_llm.append((time.perf_counter() - t0) * 1000)
                fs_times.append(first_ms or tot_llm[-1])
            rows.append(
                BenchRow(
                    stage="LLM",
                    component=f"Ollama `{model}` (streaming, `think: false`)",
                    latency=f"1st sentence {np.mean(fs_times):.0f} ms / tot {np.mean(tot_llm):.0f} ms",
                    speed="CPU",
                    notes="Local Ollama HTTP streaming",
                )
            )
        except Exception as exc:
            rows.append(BenchRow("LLM", f"Ollama `{model}`", "n/a", "n/a", f"skipped: {exc}"))
        finally:
            llm.close()

    return rows


def format_markdown(rows: list[BenchRow]) -> str:
    cpu = _cpu_model_name()
    threads = os.cpu_count() or 0
    lines = [
        f"Measured on **{cpu}** ({threads} threads, **CPU-only**, no GPU):",
        "",
        "| Stage | Component | Latency | Throughput / RTF | Notes |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in rows:
        lines.append(f"| {r.stage} | {r.component} | {r.latency} | {r.speed} | {r.notes} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="CPU benchmark for the local full-duplex voice agent")
    p.add_argument(
        "--models",
        nargs="+",
        default=["qwen3:8b", "qwen2.5:3b"],
        help="Modelli Ollama da testare (default: qwen3:8b qwen2.5:3b)",
    )
    p.add_argument("--runs", type=int, default=3, help="Numero di iterazioni per componente (default: 3)")
    args = p.parse_args()

    print("Running local CPU benchmarks...\n", flush=True)
    rows = run_benchmarks(models=args.models, runs=args.runs)
    print("\n" + format_markdown(rows) + "\n")


if __name__ == "__main__":
    main()
