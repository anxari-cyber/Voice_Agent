"""Semantic end-of-turn detection with Smart Turn v3.2 (plan step A4 / roadmap Step 2.1).

The VAD only knows "silence"; people pause mid-sentence. Smart Turn looks at the last <= 8 s of
the turn's audio (intonation, rhythm, how the sentence ends) and says whether the user has
finished. Complete -> answer at once; incomplete -> keep waiting (with a cap).

Preprocessing follows the reference inference code of pipecat-ai/smart-turn (BSD-2-Clause,
Copyright (c) 2024-2025 Daily): keep the last 8 s, zero-pad at the *beginning*, Whisper log-mel
features (80 x 800) with normalisation. Runs on the CPU in ~10-20 ms.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16_000
WINDOW_S = 8


class SmartTurn:
    def __init__(self, model_path: Path | str, threshold: float = 0.5, threads: int = 1) -> None:
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        options = ort.SessionOptions()
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.features = WhisperFeatureExtractor(chunk_length=WINDOW_S)
        self.threshold = threshold
        self.last_ms = 0.0
        self.probability(np.zeros(SAMPLE_RATE, dtype=np.float32))  # warm-up

    def probability(self, audio: np.ndarray) -> float:
        """Probability (0..1) that the turn is complete, from the turn's audio (16 kHz mono)."""
        started = time.perf_counter()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        size = WINDOW_S * SAMPLE_RATE
        audio = audio[-size:] if len(audio) > size else np.pad(audio, (size - len(audio), 0))
        inputs = self.features(audio, sampling_rate=SAMPLE_RATE, return_tensors="np", padding="max_length",
                               max_length=size, truncation=True, do_normalize=True)
        features = inputs.input_features.astype(np.float32).reshape(1, 80, -1)
        value = float(np.asarray(self.session.run(None, {"input_features": features})[0]).reshape(-1)[0])
        if not 0.0 <= value <= 1.0:  # a raw logit: turn it into a probability
            value = float(1.0 / (1.0 + np.exp(-value)))
        self.last_ms = (time.perf_counter() - started) * 1000
        return value

    def is_complete(self, audio: np.ndarray) -> tuple[bool, float]:
        probability = self.probability(audio)
        return probability >= self.threshold, probability
