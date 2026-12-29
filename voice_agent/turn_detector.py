"""LiveKit Turn Detector (v0.4.1-intl, ONNX INT8 su CPU) per end-of-utterance semantico."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO_ID = "livekit/turn-detector"
DEFAULT_REVISION = "v0.4.1-intl"
MAX_HISTORY_TURNS = 6
MAX_TOKENS = 128


@dataclass(frozen=True)
class TurnPrediction:
    probability: float
    threshold: float
    is_end_of_turn: bool


def _normalize_text(text: str) -> str:
    """Normalizzazione ufficiale LiveKit multilingual: NFKC, lowercase, rimozione punteggiatura."""
    text = unicodedata.normalize("NFKC", text).lower()
    cleaned_chars: list[str] = []
    for ch in text:
        cat = unicodedata.category(ch)
        # Conserva apostrofi e trattini come da specifica LiveKit
        if ch in ("'", "-") or not cat.startswith("P"):
            cleaned_chars.append(ch)
    return re.sub(r"\s+", " ", "".join(cleaned_chars)).strip()


class LiveKitTurnDetector:
    """Predice se l'utente ha finito il turno analizzando il testo trascritto."""

    def __init__(self, revision: str = DEFAULT_REVISION, intra_op_threads: int = 4) -> None:
        model_path = hf_hub_download(REPO_ID, "onnx/model_q8.onnx", revision=revision)
        tokenizer_path = hf_hub_download(REPO_ID, "tokenizer.json", revision=revision)
        languages_path = hf_hub_download(REPO_ID, "languages.json", revision=revision)

        raw_tokenizer = Tokenizer.from_file(tokenizer_path)
        self._tokenizer = raw_tokenizer.compile() if hasattr(raw_tokenizer, "compile") else raw_tokenizer
        self._languages: dict[str, dict[str, float]] = json.loads(
            Path(languages_path).read_text(encoding="utf-8")
        )

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = intra_op_threads
        sess_opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            model_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {inp.name for inp in self._session.get_inputs()}

    def threshold_for(self, language: str) -> float:
        base = language.replace("_", "-").split("-")[0].lower()
        meta = self._languages.get(base) or self._languages.get("en") or {"threshold": 0.01}
        return float(meta["threshold"])

    def _format_chat(self, history: list[dict[str, str]], current_user_text: str) -> str:
        """Formatta gli ultimi 6 turni con chat template Qwen lasciando aperto l'ultimo turno user."""
        turns: list[tuple[str, str]] = []
        for msg in history[-(MAX_HISTORY_TURNS - 1) :]:
            role = msg.get("role", "")
            content = _normalize_text(msg.get("content", ""))
            if role in ("user", "assistant") and content:
                turns.append((role, content))

        norm_current = _normalize_text(current_user_text)
        parts: list[str] = []
        for role, content in turns:
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append(f"<|im_start|>user\n{norm_current}")
        return "".join(parts)

    def predict(
        self,
        history: list[dict[str, str]],
        current_user_text: str,
        language: str = "it",
    ) -> TurnPrediction:
        prompt = self._format_chat(history, current_user_text)
        encoding = self._tokenizer.encode(prompt)
        ids = encoding.ids[-MAX_TOKENS:]
        if not ids:
            th = self.threshold_for(language)
            return TurnPrediction(probability=0.0, threshold=th, is_end_of_turn=False)

        input_ids = np.array([ids], dtype=np.int64)
        feeds: dict[str, np.ndarray] = {"input_ids": input_ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = np.ones_like(input_ids, dtype=np.int64)

        probs = self._session.run(None, feeds)[0]
        # L'output `prob` del modello ONNX ha shape [batch_size, sequence_length]
        eou_prob = float(probs[0, -1])

        threshold = self.threshold_for(language)
        return TurnPrediction(
            probability=eou_prob,
            threshold=threshold,
            is_end_of_turn=eou_prob >= threshold,
        )
