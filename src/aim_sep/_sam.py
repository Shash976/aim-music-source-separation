"""SAM Audio stage: one stem + a text prompt -> the prompted instrument."""

from __future__ import annotations

import torch

from ._audio import fit_length, overlap_add


class SamStage:
    """Wraps Meta's SAM Audio for text-prompted separation of a mono signal.

    SAM Audio's processor takes a (channels, time) tensor that must already
    be at `processor.audio_sampling_rate`; it does not resample tensors. It
    also runs the whole input in one pass, so long recordings are cut into
    overlapping chunks here to bound memory.
    """

    def __init__(self, model, processor, device: str | torch.device = "cpu", *,
                 chunk_seconds: float | None = 30.0, overlap_seconds: float = 2.0,
                 predict_spans: bool = False, reranking_candidates: int = 1):
        if chunk_seconds is not None and chunk_seconds <= 0:
            raise ValueError(f"sam_chunk_seconds must be positive or None, got {chunk_seconds}")
        if overlap_seconds < 0:
            raise ValueError(f"sam_overlap_seconds must be >= 0, got {overlap_seconds}")
        self.model = model
        self.processor = processor
        self.device = torch.device(device)
        self.samplerate: int = int(processor.audio_sampling_rate)
        self.chunk_seconds = chunk_seconds
        self.overlap_seconds = overlap_seconds
        self.predict_spans = predict_spans
        self.reranking_candidates = reranking_candidates

    @classmethod
    def load(cls, model_id: str = "facebook/sam-audio-large",
             device: str | torch.device = "cpu", **kwargs) -> "SamStage":
        try:
            from sam_audio import SAMAudio, SAMAudioProcessor
        except ImportError as exc:
            raise ImportError(
                "SAM Audio is not installed: "
                "pip install git+https://github.com/facebookresearch/sam-audio.git"
            ) from exc
        processor = SAMAudioProcessor.from_pretrained(model_id)
        model = SAMAudio.from_pretrained(model_id).to(device).eval()
        return cls(model, processor, device=device, **kwargs)

    def __call__(self, mono: torch.Tensor, prompt: str) -> torch.Tensor:
        """Separate `prompt` from a 1-D signal at `self.samplerate`.
        Returns a 1-D float32 CPU tensor of the same length."""
        chunk = None
        if self.chunk_seconds is not None:
            chunk = round(self.chunk_seconds * self.samplerate)
        overlap = round(self.overlap_seconds * self.samplerate)
        return overlap_add(mono, chunk, overlap, lambda seg: self._run(seg, prompt))

    def _run(self, seg: torch.Tensor, prompt: str) -> torch.Tensor:
        batch = self.processor(descriptions=[prompt], audios=[seg[None]]).to(self.device)
        with torch.inference_mode():
            result = self.model.separate(batch, predict_spans=self.predict_spans,
                                         reranking_candidates=self.reranking_candidates)
        target = result.target[0].detach().to("cpu", torch.float32)
        if target.ndim > 1:
            target = target.mean(0)
        return fit_length(target, seg.shape[-1])
