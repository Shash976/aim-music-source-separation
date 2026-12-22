"""The public Separator: mixture -> Demucs -> SAM Audio -> one stem per target."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch

from ._audio import AudioInput, fit_length, load_audio, resample
from ._demucs import DemucsStage
from ._sam import SamStage

DEFAULT_DEMUCS_MODEL = "htdemucs_6s"
DEFAULT_SAM_MODEL = "large"
FALLBACK_STEM = "other"

# Short names for SAM Audio's released checkpoints. Any other value is used
# as a Hugging Face model id or local path as-is.
SAM_MODELS = {
    size: f"facebook/sam-audio-{size}"
    for size in ("small", "base", "large", "small-tv", "base-tv", "large-tv")
}


def resolve_sam_model(name: str) -> str:
    """Map a short SAM Audio name ("small", "large-tv", ...) to its HF id."""
    return SAM_MODELS.get(name.strip().lower(), name)


class Separator:
    """Loads Demucs and SAM Audio once and separates any number of targets.

    Routing per target:

    * a target Demucs has a stem for (htdemucs_6s: piano, guitar, vocals,
      drums, bass): mix -> that Demucs stem -> SAM with the target as prompt
    * anything else (violin, flute, cello, ...): mix -> Demucs "other" stem
      -> SAM with the target as prompt

    Args:
        demucs_model: Demucs pretrained model name, e.g. "htdemucs_6s",
            "htdemucs", "htdemucs_ft". Routing follows the model's stems.
        sam_model: SAM Audio checkpoint: "small", "base", "large" or a
            "-tv" variant ("large-tv"), or any Hugging Face id / local path.
            The checkpoints are gated: request access on the model page,
            then `hf auth login`.
        device: "cuda", "mps", "cpu", ...; defaults to CUDA, then Apple's
            MPS, then CPU, whichever is available first.
        demucs_segment: Demucs chunk length in seconds; lower it if VRAM runs
            out (htdemucs models allow at most 7.8).
        demucs_shifts: random time shifts Demucs averages over. 1 (the
            demucs CLI default) means repeated runs differ slightly; 0 makes
            them identical; more is slower and slightly better.
        sam_chunk_seconds: SAM runs on chunks this long, crossfaded, so long
            recordings fit in memory. None runs SAM on the whole stem at once.
        sam_overlap_seconds: crossfade length between SAM chunks.
        predict_spans, reranking_candidates: passed to SAM Audio's
            `separate()`; raising them trades speed and memory for quality.
        demucs, sam: prebuilt stages to use instead of loading the models
            (for tests, or to share loaded models between Separators).
    """

    def __init__(
        self,
        demucs_model: str = DEFAULT_DEMUCS_MODEL,
        sam_model: str = DEFAULT_SAM_MODEL,
        device: str | torch.device | None = None,
        *,
        demucs_segment: float | None = None,
        demucs_shifts: int = 1,
        sam_chunk_seconds: float | None = 30.0,
        sam_overlap_seconds: float = 2.0,
        predict_spans: bool = False,
        reranking_candidates: int = 1,
        demucs: DemucsStage | None = None,
        sam: SamStage | None = None,
    ):
        if device is None:
            device = _default_device()
        self.device = torch.device(device)
        self.demucs = demucs if demucs is not None else DemucsStage.load(
            demucs_model, device=self.device, segment=demucs_segment, shifts=demucs_shifts)
        self.sam = sam if sam is not None else SamStage.load(
            resolve_sam_model(sam_model), device=self.device,
            chunk_seconds=sam_chunk_seconds, overlap_seconds=sam_overlap_seconds,
            predict_spans=predict_spans, reranking_candidates=reranking_candidates)
        if FALLBACK_STEM not in self.demucs.sources:
            raise ValueError(f"Demucs model has no {FALLBACK_STEM!r} stem: {self.demucs.sources}")

    @property
    def demucs_stems(self) -> tuple[str, ...]:
        """Targets that get their own Demucs stem (all others use "other")."""
        return tuple(s for s in self.demucs.sources if s != FALLBACK_STEM)

    def route(self, target: str) -> str:
        """Name of the Demucs stem that `target` is separated from."""
        name = _prompt(target)
        return name if name in self.demucs_stems else FALLBACK_STEM

    def separate(
        self,
        audio: AudioInput,
        targets: Iterable[str] | str,
        sr: int | None = None,
    ) -> tuple[dict[str, np.ndarray], int]:
        """Separate each target from a recording.

        Args:
            audio: path to an audio file, or an array/tensor shaped (time,),
                (channels, time) or (time, channels) together with `sr`.
            targets: instrument names, e.g. ["piano", "violin", "flute"].
                Each is lowercased for routing and used as SAM's text prompt.
            sr: sample rate of `audio` when it is an array.

        Returns:
            ({target: mono float32 array}, sample_rate), with every array at
            the input's sample rate and exactly the input's length. Keys are
            the targets as given.
        """
        targets = [targets] if isinstance(targets, str) else list(targets)
        if not targets:
            raise ValueError("targets is empty")
        for t in targets:
            if not isinstance(t, str) or not t.strip():
                raise ValueError(f"each target must be a non-empty string, got {t!r}")

        wav, rate = load_audio(audio, sr)
        length = wav.shape[-1]
        stems = self.demucs(wav, rate)  # one Demucs pass serves every target
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        elif self.device.type == "mps":
            torch.mps.empty_cache()

        sam_inputs: dict[str, torch.Tensor] = {}
        by_prompt: dict[str, np.ndarray] = {}  # "Piano" and "piano" share one SAM run
        out: dict[str, np.ndarray] = {}
        for target in targets:
            prompt = _prompt(target)
            if prompt not in by_prompt:
                source = self.route(target)
                if source not in sam_inputs:
                    mono = stems[source].mean(0)
                    sam_inputs[source] = resample(mono, self.demucs.samplerate, self.sam.samplerate)
                est = self.sam(sam_inputs[source], prompt)
                est = fit_length(resample(est, self.sam.samplerate, rate), length)
                by_prompt[prompt] = out[target] = est.numpy().astype(np.float32, copy=False)
            elif target not in out:
                out[target] = by_prompt[prompt].copy()
        return out, rate


def _default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def _prompt(target: str) -> str:
    return target.strip().lower()
