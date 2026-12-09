# aim-sep

Instrument stems from full recordings, built to feed automatic music transcription (AMT). The pipeline is Demucs (`htdemucs_6s`, the 6-stem model) followed by Meta's [SAM Audio](https://github.com/facebookresearch/sam-audio), with the instrument name as SAM's text prompt.

From Purdue's AI for Music (AIM) group, music source separation subteam.

```python
from aim_sep import Separator

sep = Separator()   # loads Demucs + SAM Audio once
stems, sr = sep.separate("concerto.wav", targets=["piano", "violin", "flute"])
# stems == {"piano": array, "violin": array, "flute": array}
# each a mono float32 numpy array at the input's sample rate and length
```

## How each target is separated

| Target | Path |
|---|---|
| A Demucs stem: `piano`, `guitar`, `vocals`, `drums`, `bass` | mix → that Demucs stem → SAM, prompted with the target |
| Anything else: `violin`, `flute`, `cello`, ... | mix → Demucs `other` stem → SAM, prompted with the target |

Demucs runs once per call however many targets you ask for, and targets that share the `other` stem reuse it. `sep.route("violin")` tells you which Demucs stem a target comes from. Targets are lowercased for routing and for the prompt; SAM Audio works best with short noun phrases ("violin", "french horn").

## Install

Python 3.11 or newer. Use a virtual environment.

1. Install PyTorch with CUDA **first**, using the command from [pytorch.org](https://pytorch.org/get-started/locally/). For example:
   ```
   pip install torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128
   ```
   Plain `pip install torch` on Windows gives a CPU-only build.
2. Install aim-sep. This also installs Demucs and SAM Audio, which comes from Meta's GitHub repository because it is not on PyPI:
   ```
   pip install git+https://github.com/<owner>/<repo>.git
   ```
3. SAM Audio's weights are gated. Request access on the [facebook/sam-audio-large](https://huggingface.co/facebook/sam-audio-large) page (or whichever checkpoint you use), then log in once:
   ```
   hf auth login
   ```

Weights for both models download on first use.

## Options

```python
Separator(
    demucs_model="htdemucs_6s",
    sam_model="facebook/sam-audio-large",  # also -small, -base, and -tv variants
    device=None,                # "cuda" when available, else "cpu"
    demucs_segment=None,        # seconds per Demucs chunk; lower it if VRAM runs out (max 7.8)
    sam_chunk_seconds=30.0,     # SAM runs on 30 s chunks, crossfaded; None = whole stem at once
    sam_overlap_seconds=2.0,
    predict_spans=False,        # SAM options: better quality, slower, more memory
    reranking_candidates=1,
)
```

`separate()` also takes an array instead of a path: `sep.separate(audio, ["cello"], sr=44100)`, where `audio` is shaped `(time,)`, `(channels, time)` or `(time, channels)`.

## Notes

- **Long recordings.** SAM Audio processes its whole input in one pass, so memory grows with length. aim-sep runs SAM on overlapping chunks (30 s by default) and crossfades them. If you run out of GPU memory, lower `sam_chunk_seconds` or use a smaller SAM checkpoint.
- **Sample rates.** Demucs runs at 44.1 kHz and SAM Audio at its own rate (48 kHz); aim-sep resamples between them and back to your input's rate, and trims or pads every stem to the input's exact length.
- **DC offset.** The Demucs stage normalises like demucs' own CLI, but splits the mixture's DC offset evenly across the stems instead of adding all of it to every stem, so the stems still sum to the mixture.
- **Licences.** Demucs is MIT. SAM Audio and its weights are under Meta's SAM License; check it fits your use.

## Development

```
pip install -e ".[dev]"
pytest
```

The tests use stand-in models for routing, shapes and lengths, plus one test (`-m demucs`) that runs the real htdemucs_6s on CPU. Run `pytest -m "not demucs"` to skip it.
