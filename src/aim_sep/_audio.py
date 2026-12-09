"""Audio helpers shared by the Demucs and SAM stages."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Union

import julius
import numpy as np
import soundfile as sf
import torch

AudioInput = Union[str, os.PathLike, np.ndarray, torch.Tensor]


def load_audio(audio: AudioInput, sr: int | None = None) -> tuple[torch.Tensor, int]:
    """Return audio as a float32 (channels, time) tensor and its sample rate.

    `audio` is either a path to anything soundfile can read, or an array or
    tensor shaped (time,), (channels, time) or (time, channels), in which
    case `sr` is required. Integer PCM arrays are scaled to [-1, 1].
    """
    if isinstance(audio, (str, os.PathLike)):
        if sr is not None:
            raise ValueError("sr is only for array input; a file carries its own sample rate")
        data, rate = sf.read(os.fspath(audio), always_2d=True, dtype="float32")
        wav = torch.from_numpy(np.ascontiguousarray(data.T))
    else:
        if sr is None:
            raise ValueError("pass sr= when giving audio as an array")
        if isinstance(audio, torch.Tensor):
            audio = audio.detach().cpu().numpy()
        arr = np.asarray(audio)
        if np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.float32) / float(np.iinfo(arr.dtype).max + 1)
        wav = torch.from_numpy(np.array(arr, dtype=np.float32))
        if wav.ndim == 1:
            wav = wav[None]
        elif wav.ndim != 2:
            raise ValueError(f"expected 1-D or 2-D audio, got shape {tuple(wav.shape)}")
        elif wav.shape[0] > wav.shape[1]:
            wav = wav.T  # (time, channels): a clip has more samples than channels
        rate = sr
    if wav.shape[-1] == 0:
        raise ValueError("audio is empty")
    return wav.contiguous(), int(rate)


def resample(wav: torch.Tensor, old_sr: int, new_sr: int) -> torch.Tensor:
    """Resample along the last axis."""
    if old_sr == new_sr:
        return wav
    return julius.resample_frac(wav, int(old_sr), int(new_sr))


def fit_length(wav: torch.Tensor, length: int) -> torch.Tensor:
    """Trim or zero-pad the last axis to exactly `length` samples."""
    n = wav.shape[-1]
    if n == length:
        return wav
    if n > length:
        return wav[..., :length]
    return torch.nn.functional.pad(wav, (0, length - n))


def overlap_add(
    x: torch.Tensor,
    chunk: int | None,
    overlap: int,
    fn: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Apply `fn` to a 1-D signal in chunks of `chunk` samples, crossfading
    `overlap` samples between neighbours. `fn` maps a 1-D chunk to a 1-D
    output of (about) the same length. With `chunk=None`, or a signal that
    fits in one chunk, `fn` runs once on the whole signal."""
    n = x.shape[-1]
    if chunk is None or n <= chunk:
        return fit_length(fn(x).to(torch.float32), n)
    overlap = max(0, min(overlap, chunk // 2))
    hop = chunk - overlap
    # Every chunk is full length: the last one is pulled back to end at n.
    starts = list(range(0, n - chunk, hop)) + [n - chunk]
    window = torch.ones(chunk)
    if overlap:
        ramp = torch.linspace(0, 1, overlap + 2)[1:-1]  # never exactly 0
        window[:overlap] = ramp
        window[-overlap:] = ramp.flip(0)
    out = torch.zeros(n)
    weight = torch.zeros(n)
    for start in starts:
        seg = fit_length(fn(x[start : start + chunk]).to(torch.float32), chunk)
        out[start : start + chunk] += seg * window
        weight[start : start + chunk] += window
    return out / weight
