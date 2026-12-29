"""Streaming Silero VAD (ONNX, CPU) frame-by-frame a 16 kHz."""

from __future__ import annotations

import numpy as np
import onnx_asr


class StreamingSileroVAD:
    """Wrapper stateful su Silero VAD ONNX per finestre da 32 ms (512 campioni @ 16 kHz)."""

    SAMPLE_RATE = 16_000
    FRAME_SAMPLES = 512  # 32 ms
    CONTEXT_SAMPLES = 64

    def __init__(self) -> None:
        adapter = onnx_asr.load_vad("silero", providers=["CPUExecutionProvider"])
        self._session = adapter.vad._model
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, self.CONTEXT_SAMPLES), dtype=np.float32)

    def speech_prob(self, frame_16k: np.ndarray) -> float:
        """Restituisce la probabilità di parlato [0.0, 1.0] per un frame da 512 campioni float32."""
        frame = np.asarray(frame_16k, dtype=np.float32).reshape(1, -1)
        if frame.shape[1] != self.FRAME_SAMPLES:
            raise ValueError(f"Attesi {self.FRAME_SAMPLES} campioni, ricevuti {frame.shape[1]}")

        inp = np.concatenate((self._context, frame), axis=1)
        output, new_state = self._session.run(
            ["output", "stateN"],
            {
                "input": inp,
                "state": self._state,
                "sr": np.array([self.SAMPLE_RATE], dtype=np.int64),
            },
        )
        self._state = new_state
        self._context = frame[:, -self.CONTEXT_SAMPLES :].copy()
        return float(output[0, 0])
