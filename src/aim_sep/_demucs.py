"""Demucs stage: mixture -> named stems."""

from __future__ import annotations

import torch

from ._audio import resample


class DemucsStage:
    """Wraps a pretrained Demucs model.

    Calling it returns {stem name: (channels, time) tensor at
    `self.samplerate`}. The normalisation matches demucs' own CLI except for
    the DC offset, which is split across the stems so they still sum to the
    mixture (the CLI adds the full mean to every stem).
    """

    def __init__(self, model, device: str | torch.device = "cpu", segment: float | None = None,
                 shifts: int = 1):
        self.model = model
        self.device = torch.device(device)
        self.segment = segment
        self.shifts = shifts
        self.sources: list[str] = list(model.sources)
        self.samplerate: int = int(model.samplerate)
        self.channels: int = int(model.audio_channels)

    @classmethod
    def load(cls, name: str = "htdemucs_6s", device: str | torch.device = "cpu",
             segment: float | None = None, shifts: int = 1) -> "DemucsStage":
        from demucs.pretrained import get_model

        model = get_model(name)
        model.eval()
        return cls(model, device=device, segment=segment, shifts=shifts)

    def __call__(self, wav: torch.Tensor, sr: int) -> dict[str, torch.Tensor]:
        from demucs.apply import apply_model
        from demucs.audio import convert_audio_channels

        wav = convert_audio_channels(wav, self.channels)
        wav = resample(wav, sr, self.samplerate)
        ref = wav.mean(0)
        mean = ref.mean()
        std = ref.std() + 1e-8
        wav = (wav - mean) / std
        with torch.no_grad():
            sources = apply_model(self.model, wav[None], device=self.device,
                                  shifts=self.shifts, segment=self.segment,
                                  progress=False)[0]
        # Split the mixture's DC offset across the stems so they still sum to
        # the mixture. Adding the full mean to every stem (what demucs' own CLI
        # does) leaves (n_stems - 1) * mean of extra DC in the sum.
        sources = sources.cpu() * std + mean / len(self.sources)
        return dict(zip(self.sources, sources))
