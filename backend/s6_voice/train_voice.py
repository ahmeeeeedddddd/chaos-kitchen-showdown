from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .audio_features import VOICE_COMMANDS, extract_mfcc, read_wav_file
from .hmm_recognizer import VoiceRecognizer

DEFAULT_DATA_DIR = Path("backend/s6_voice/data")
DEFAULT_MODEL_PATH = Path("backend/artifacts/voice_hmm.pkl")
DEFAULT_REPORT_PATH = Path("backend/artifacts/voice_report.json")


# Convert a command label into a safe subfolder name.
def command_slug(command: str) -> str:
    return command.strip().lower().replace(" ", "_")


# Load all recorded WAV samples from data_dir/<command_slug>/*.wav as MFCC arrays.
def load_voice_dataset(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, list[np.ndarray]]:
    root = Path(data_dir)
    dataset: dict[str, list[np.ndarray]] = {}
    for cmd in VOICE_COMMANDS:
        folder = root / command_slug(cmd)
        if not folder.exists():
            continue
        clips = sorted(folder.glob("*.wav"))
        feats = []
        for clip in clips:
            audio, sr = read_wav_file(clip)
            feats.append(extract_mfcc(audio, sr))
        if feats:
            dataset[cmd] = feats
    return dataset


# Count recorded WAV samples per command for the GUI Voice Trainer panel.
def sample_counts(data_dir: str | Path = DEFAULT_DATA_DIR) -> dict[str, int]:
    root = Path(data_dir)
    return {
        cmd: len(list((root / command_slug(cmd)).glob("*.wav"))) if (root / command_slug(cmd)).exists() else 0
        for cmd in VOICE_COMMANDS
    }


# Evaluate recognizer with stratified hold-out split (20% or at least 1 clip/command).
def evaluate_split(dataset: dict[str, list[np.ndarray]], seed: int = 42) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    train_set: dict[str, list[np.ndarray]] = {}
    test_set: dict[str, list[np.ndarray]] = {}
    for cmd, seqs in dataset.items():
        if len(seqs) < 2:
            train_set[cmd] = seqs
            continue
        idx = rng.permutation(len(seqs))
        n_test = max(1, int(round(len(seqs) * 0.2)))
        test_set[cmd] = [seqs[i] for i in idx[:n_test]]
        train_set[cmd] = [seqs[i] for i in idx[n_test:]]

    labels = sorted(train_set.keys())
    matrix = {c: {c2: 0 for c2 in labels} for c in labels}
    correct = total = 0
    if test_set:
        rec = VoiceRecognizer(seed=seed)
        rec.fit(train_set)
        for true_cmd, seqs in test_set.items():
            for feat in seqs:
                pred = rec.predict(feat)["top_command"]
                matrix[true_cmd][pred] = matrix[true_cmd].get(pred, 0) + 1
                correct += int(pred == true_cmd)
                total += 1
    return {
        "accuracy": round(correct / total, 3) if total else None,
        "tested": total,
        "correct": correct,
        "labels": labels,
        "confusion_matrix": matrix,
    }


# Train on all available WAV recordings, save the HMM bundle and evaluation report.
def train_voice_models(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    report_path: str | Path = DEFAULT_REPORT_PATH,
    seed: int = 42,
) -> dict[str, Any]:
    dataset = load_voice_dataset(data_dir)
    if not dataset:
        raise ValueError(f"No WAV samples found in {data_dir}. Record samples first.")
    eval_report = evaluate_split(dataset, seed=seed)
    rec = VoiceRecognizer(seed=seed)
    fit_info = rec.fit(dataset)
    rec.save(model_path)
    report = {
        "commands_trained": list(dataset.keys()),
        "samples": {k: len(v) for k, v in dataset.items()},
        "fit": fit_info,
        "evaluation": eval_report,
    }
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    Path(report_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# Parse CLI flags for voice model training.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MFCC + GMM-HMM voice command recognizer.")
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# CLI entry point printing accuracy and confusion matrix.
def main() -> None:
    args = parse_args()
    report = train_voice_models(data_dir=args.data_dir, model_path=args.model_path, seed=args.seed)
    ev = report["evaluation"]
    print(f"Trained {len(report['commands_trained'])} commands -> {args.model_path}")
    if ev["accuracy"] is not None:
        print(f"Held-out accuracy: {ev['accuracy']*100:.1f}% ({ev['correct']}/{ev['tested']})")
        print("Confusion matrix (rows=true, cols=pred):")
        labels = ev["labels"]
        print("            " + " ".join(f"{l[:6]:>6s}" for l in labels))
        for r in labels:
            row = " ".join(f"{ev['confusion_matrix'][r].get(c, 0):6d}" for c in labels)
            print(f"{r[:11]:11s} {row}")


if __name__ == "__main__":
    main()
