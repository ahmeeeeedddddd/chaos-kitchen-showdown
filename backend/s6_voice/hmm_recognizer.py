from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np
from hmmlearn import hmm


# Build a regularized left-to-right Bakis GMM-HMM for one isolated command.
def _make_left_to_right_hmm(
    n_states: int = 4, n_mix: int = 2, n_iter: int = 35, seed: int = 42
) -> hmm.GMMHMM:
    model = hmm.GMMHMM(
        n_components=n_states,
        n_mix=n_mix,
        covariance_type="diag",
        n_iter=n_iter,
        init_params="mcw",
        params="tmcw",
        random_state=seed,
        min_covar=1e-2,
        # Positive priors keep diagonal covariances & mixture weights strictly valid on small datasets.
        covars_prior=1e-1,
        covars_weight=1.0,
        weights_prior=1.1,
    )
    # Start in state 0 and allow self-loops or advancing to the next state (Bakis topology).
    startprob = np.zeros(n_states, dtype=np.float64)
    startprob[0] = 1.0
    transmat = np.zeros((n_states, n_states), dtype=np.float64)
    for i in range(n_states - 1):
        transmat[i, i] = 0.7
        transmat[i, i + 1] = 0.3
    transmat[n_states - 1, n_states - 1] = 1.0
    model.startprob_ = startprob
    model.transmat_ = transmat
    return model


# Ensure fitted transition rows remain valid probability distributions.
def _sanitize_model(model: hmm.GMMHMM) -> bool:
    if not np.isfinite(model.means_).all() or not np.isfinite(model.covars_).all():
        return False
    if not np.isfinite(model.weights_).all():
        return False
    T = model.transmat_.copy()
    for i in range(T.shape[0]):
        row = np.nan_to_num(T[i], nan=0.0, posinf=0.0, neginf=0.0)
        s = row.sum()
        if s <= 0.0:
            row[:] = 0.0
            row[i] = 1.0
        else:
            row /= s
        T[i] = row
    model.transmat_ = T
    return True


# Classical isolated-word recognizer: one GMM-HMM per command over MFCC features.
class VoiceRecognizer:
    # Configure HMM topology and rejection sensitivity.
    def __init__(
        self,
        n_states: int = 4,
        n_mix: int = 2,
        n_iter: int = 35,
        reject_z: float = 4.0,
        seed: int = 42,
    ) -> None:
        self.n_states = n_states
        self.n_mix = n_mix
        self.n_iter = n_iter
        self.reject_z = reject_z
        self.seed = seed
        self.models: dict[str, hmm.GMMHMM] = {}
        self.score_stats: dict[str, tuple[float, float]] = {}

    # True once at least one command model is fitted.
    @property
    def is_trained(self) -> bool:
        return len(self.models) > 0

    # Fit one GMM-HMM per command on lists of (T, D) MFCC sequences.
    def fit(self, dataset: dict[str, list[np.ndarray]]) -> dict[str, Any]:
        self.models = {}
        self.score_stats = {}
        summary: dict[str, Any] = {}
        for cmd, seqs in dataset.items():
            if not seqs:
                continue
            X = np.vstack(seqs)
            lengths = [len(s) for s in seqs]
            n_states = min(self.n_states, max(2, min(lengths) // 3))
            n_mix = 1 if len(X) < n_states * self.n_mix * 8 else self.n_mix

            model = _make_left_to_right_hmm(n_states=n_states, n_mix=n_mix, n_iter=self.n_iter, seed=self.seed)
            model.fit(X, lengths)
            if not _sanitize_model(model) and n_mix > 1:
                # Fall back to single-mixture GMM-HMM if multi-mixture degenerated on few frames.
                model = _make_left_to_right_hmm(n_states=n_states, n_mix=1, n_iter=self.n_iter, seed=self.seed)
                model.fit(X, lengths)
                _sanitize_model(model)

            self.models[cmd] = model
            per_frame = [model.score(s) / max(1, len(s)) for s in seqs]
            mean = float(np.mean(per_frame))
            std = float(np.std(per_frame)) + 1.0
            self.score_stats[cmd] = (mean, std)
            summary[cmd] = {"samples": len(seqs), "mean_ll": round(mean, 2), "std_ll": round(std, 2)}
        return summary

    # Score MFCC frames against every command HMM and return the best match.
    def predict(self, features: np.ndarray) -> dict[str, Any]:
        if not self.models:
            return {"command": "unknown", "accepted": False, "confidence": 0.0, "scores": {}}
        scores: dict[str, float] = {}
        n_frames = max(1, len(features))
        for cmd, model in self.models.items():
            try:
                scores[cmd] = float(model.score(features) / n_frames)
            except Exception:
                scores[cmd] = -1e9
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_cmd, best_ll = ranked[0]
        mean, std = self.score_stats.get(best_cmd, (best_ll, 10.0))
        z_drop = (mean - best_ll) / max(std, 1.0)
        vals = np.array([v for _, v in ranked], dtype=np.float64)
        shifted = np.exp(np.clip(vals - vals[0], -50.0, 0.0))
        confidence = float(shifted[0] / shifted.sum())
        accepted = z_drop <= self.reject_z
        return {
            "command": best_cmd if accepted else "unknown",
            "top_command": best_cmd,
            "accepted": accepted,
            "confidence": round(confidence, 3),
            "scores": {k: round(v, 2) for k, v in ranked},
        }

    # Save fitted GMM-HMMs and calibration stats to disk.
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "n_states": self.n_states,
            "n_mix": self.n_mix,
            "reject_z": self.reject_z,
            "models": self.models,
            "score_stats": self.score_stats,
        }
        with path.open("wb") as f:
            pickle.dump(payload, f)

    # Load fitted GMM-HMMs and calibration stats from disk.
    def load(self, path: str | Path) -> None:
        with Path(path).open("rb") as f:
            payload = pickle.load(f)
        self.n_states = payload["n_states"]
        self.n_mix = payload["n_mix"]
        self.reject_z = payload["reject_z"]
        self.models = payload["models"]
        self.score_stats = payload["score_stats"]
