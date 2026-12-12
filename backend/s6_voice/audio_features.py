from __future__ import annotations

import io
import wave
from pathlib import Path

import librosa
import numpy as np

# Spoken commands recognized by the GMM-HMM system.
VOICE_COMMANDS: tuple[str, ...] = (
    "start",
    "pause",
    "reset",
    "step",
    "status",
    "next agent",
    "q learning",
    "sarsa",
    "monte carlo",
    "ensemble",
)
TARGET_SR = 16_000


# Decode raw WAV bytes into a mono float32 waveform at TARGET_SR.
def read_wav_bytes(raw: bytes, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf

        audio, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except Exception:
        with wave.open(io.BytesIO(raw), "rb") as wf:
            sr = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        dtype = np.int16 if width == 2 else np.int32 if width == 4 else np.uint8
        arr = np.frombuffer(frames, dtype=dtype).astype(np.float32)
        if width == 2:
            arr /= 32768.0
        elif width == 4:
            arr /= 2147483648.0
        else:
            arr = (arr - 128.0) / 128.0
        audio = arr.reshape(-1, channels).mean(axis=1) if channels > 1 else arr
    if sr != target_sr and len(audio) > 0:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return np.asarray(audio, dtype=np.float32), sr


# Read a WAV file from disk into a mono float32 waveform at TARGET_SR.
def read_wav_file(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    return read_wav_bytes(Path(path).read_bytes(), target_sr=target_sr)


# Trim leading and trailing silence using frame-level energy (no ML).
def trim_silence(audio: np.ndarray, top_db: float = 25.0) -> np.ndarray:
    if len(audio) < 400:
        return audio
    trimmed, _ = librosa.effects.trim(audio, top_db=top_db, frame_length=512, hop_length=160)
    return trimmed if len(trimmed) >= 400 else audio


# Extract 13 MFCCs + delta + delta-delta (39 dims/frame) with per-utterance CMVN.
def extract_mfcc(audio: np.ndarray, sr: int = TARGET_SR, n_mfcc: int = 13) -> np.ndarray:
    clean = trim_silence(np.asarray(audio, dtype=np.float32))
    # Pad very short clips so delta computation always has enough frames.
    min_samples = int(0.25 * sr)
    if len(clean) < min_samples:
        clean = np.pad(clean, (0, min_samples - len(clean)))
    # Pre-emphasis boosts higher speech formants before FFT.
    clean = np.append(clean[0], clean[1:] - 0.97 * clean[:-1])
    mfcc = librosa.feature.mfcc(y=clean, sr=sr, n_mfcc=n_mfcc, n_fft=512, hop_length=160, win_length=400)
    width = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
    width = max(3, width)
    if mfcc.shape[1] < 3:
        mfcc = np.repeat(mfcc, 3, axis=1)
    d1 = librosa.feature.delta(mfcc, width=width)
    d2 = librosa.feature.delta(mfcc, order=2, width=width)
    feats = np.vstack([mfcc, d1, d2]).T.astype(np.float64)
    # Cepstral Mean and Variance Normalization reduces mic/volume drift.
    mean = feats.mean(axis=0, keepdims=True)
    std = feats.std(axis=0, keepdims=True) + 1e-6
    return (feats - mean) / std
