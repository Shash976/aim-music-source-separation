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

### You need

- **Python 3.11 or 3.12. Not 3.13 or newer.** Some of SAM Audio's dependencies require numpy 1.x, which doesn't install on Python 3.13+. You can keep a newer Python for everything else; on Windows, `py -0` lists the versions you have, and [python.org](https://www.python.org/downloads/) has 3.11 and 3.12 installers.
- **Git** (`git --version`). pip uses it to fetch this package and SAM Audio from GitHub.
- **An NVIDIA GPU, or an Apple Silicon Mac** (see [Install on a Mac](#install-on-a-mac)). CPU works but is slow.
- **A Hugging Face account with access to SAM Audio.** The weights are gated: open [facebook/sam-audio-large](https://huggingface.co/facebook/sam-audio-large), log in and request access. Approval can take a while, so do this first.

### Steps

Run these in a terminal, in the folder where you want the environment. The commands are for Windows PowerShell; Linux differences are noted under steps 1 and 2. **On a Mac, follow [Install on a Mac](#install-on-a-mac) instead.**

1. Make a virtual environment with Python 3.11 (or 3.12), so nothing touches your other projects:
   ```
   py -3.11 -m venv .venv
   ```
   On Linux: `python3.11 -m venv .venv`
2. Activate it (do this again in every new terminal):
   ```
   .venv\Scripts\activate
   ```
   On Linux: `source .venv/bin/activate`

   If PowerShell says running scripts is disabled, allow local scripts for your user once, then activate again:
   ```
   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
   ```
3. Install PyTorch with CUDA **before** anything else. Plain `pip install torch` on Windows gives a CPU-only build. This is the CUDA 12.8 build; if your driver needs another, get the command from [pytorch.org](https://pytorch.org/get-started/locally/) (Pip, your CUDA version). Keep the `<2.16`: SAM Audio does not work with newer PyTorch, and pip could replace it with a CPU-only build in step 4.
   ```
   pip install "torch<2.16" torchaudio torchvision --index-url https://download.pytorch.org/whl/cu128
   ```
4. Install aim-sep. This also pulls in Demucs and SAM Audio, which is why it takes a few minutes:
   ```
   pip install git+https://github.com/Shash976/aim-music-source-separation.git
   ```
5. Log in to Hugging Face so SAM Audio's weights can download. Paste an access token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) (a "Read" token is enough):
   ```
   hf auth login
   ```
6. Check that the GPU is visible (should print `True`):
   ```
   python -c "import torch; print(torch.cuda.is_available())"
   ```

### Install on a Mac

For Apple Silicon Macs. Plain `pip install` fails here, because one of SAM Audio's dependencies (`decord`) has no Apple Silicon build; [uv](https://docs.astral.sh/uv/getting-started/installation/) can skip it, and also fetches the right Python. Run the install from inside the cloned folder, because that is where uv reads the setting from:

```
git clone https://github.com/Shash976/aim-music-source-separation.git
cd aim-music-source-separation
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e .
hf auth login
python -c "import torch; print(torch.backends.mps.is_available())"
```

The last command should print `True`; aim-sep then uses the GPU (MPS) by itself. To update later, run `git pull` and `uv pip install -e .` again.

Memory is shared with the rest of the system, so pick a smaller SAM model than the default:

```python
sep = Separator(sam_model="base")
```

On a 24 GB M5 Pro, `base` took about 30 s per target for a 30 s clip. Memory peaked at about 21 GB, Demucs included, so close other large apps first. If that is too much, `sam_chunk_seconds=20` peaked at about 17 GB. Avoid going much lower: with 10 s chunks SAM often returned the wrong instrument (see [Notes](#notes)). `large` also runs but needs about 28 GB, so with 24 GB it spills onto disk: a 30 s clip took between 1.5 and 15 minutes per target. `predict_spans=True` and `reranking_candidates` above 1 load extra models and are untested on MPS.

### First run

Save this as `separate.py` next to a recording and run `python separate.py`. The first run downloads the Demucs and SAM Audio weights (a few GB); later runs start straight away.

```python
import soundfile as sf
from aim_sep import Separator

sep = Separator()
stems, sr = sep.separate("concerto.wav", targets=["piano", "violin", "flute"])
for name, audio in stems.items():
    sf.write(f"{name}.wav", audio, sr)
    print(f"wrote {name}.wav (from the Demucs {sep.route(name)!r} stem)")
```

If it runs out of GPU memory, try `Separator(sam_model="small", sam_chunk_seconds=15)`.

## Choosing models

Both models are settings, and their weights download the first time each one is used, so you can switch without reinstalling anything.

### SAM Audio size

```python
Separator(sam_model="small")      # or "base", "large" (default)
Separator(sam_model="large-tv")   # or "small-tv", "base-tv"
```

| `sam_model` | Checkpoint | Use it when |
|---|---|---|
| `"small"` | `facebook/sam-audio-small` | Low GPU memory, quick tests |
| `"base"` | `facebook/sam-audio-base` | A middle ground |
| `"large"` (default) | `facebook/sam-audio-large` | Best quality, needs the most memory |
| `"small-tv"`, `"base-tv"`, `"large-tv"` | `facebook/sam-audio-*-tv` | Meta reports these are better at getting the right target sound |

Any other value is passed to Hugging Face as a model id or a local folder. If a checkpoint asks for access, request it on its Hugging Face page with the same account you logged in with.

### Demucs model

```python
Separator(demucs_model="htdemucs_6s")   # default
```

| `demucs_model` | Stems | Notes |
|---|---|---|
| `"htdemucs_6s"` (default) | drums, bass, other, vocals, guitar, piano | Piano and guitar get their own stem before SAM |
| `"htdemucs"` | drums, bass, other, vocals | Piano and guitar go through `other` |
| `"htdemucs_ft"` | drums, bass, other, vocals | Fine-tuned 4-stem model, slower |

Routing follows whichever model you pick: a target goes through its own Demucs stem if the model has one, otherwise through `other`.

### Updating

```
pip install --upgrade --force-reinstall --no-deps git+https://github.com/Shash976/aim-music-source-separation.git
```

## Options

```python
Separator(
    demucs_model="htdemucs_6s",
    sam_model="large",          # see "Choosing models"
    device=None,                # "cuda" if available, else "mps" (Mac), else "cpu"
    demucs_segment=None,        # seconds per Demucs chunk; lower it if VRAM runs out (max 7.8)
    demucs_shifts=1,            # 0 = identical output on every run (see Notes)
    sam_chunk_seconds=30.0,     # SAM runs on 30 s chunks, crossfaded; None = whole stem at once
    sam_overlap_seconds=2.0,
    predict_spans=False,        # SAM options: better quality, slower, more memory
    reranking_candidates=1,
)
```

`separate()` also takes an array instead of a path: `sep.separate(audio, ["cello"], sr=44100)`, where `audio` is shaped `(time,)`, `(channels, time)` or `(time, channels)`.

## Notes

- **Long recordings.** SAM Audio processes its whole input in one pass, so memory grows with length. aim-sep runs SAM on overlapping chunks (30 s by default) and crossfades them. If you run out of GPU memory, use a smaller SAM model before lowering `sam_chunk_seconds`. Each chunk starts from its own random noise, so short chunks can switch to the wrong instrument partway through: on a synthetic piano and guitar clip, asking `base` for piano gave guitar in at least one section in 4 of 4 runs with 10 s chunks, and in 0 of 4 with 30 s.
- **Sample rates.** Demucs runs at 44.1 kHz and SAM Audio at its own rate (48 kHz); aim-sep resamples between them and back to your input's rate, and trims or pads every stem to the input's exact length.
- **Warnings you can ignore.** Importing SAM Audio may print `xFormers can't load C++/CUDA extensions` (and a `pynvml` deprecation warning). SAM Audio only needs xformers to be importable; it does its attention with PyTorch's own kernels, so separation is unaffected. aim-sep pins `xformers<0.0.36` because 0.0.36 breaks SAM Audio's import on a normal pip install.
- **Repeatability.** By default Demucs applies a random time shift on each run (as its own CLI does), so two runs on the same file differ slightly. For identical output every time, for example when scoring a transcription system, use `Separator(demucs_shifts=0)`.
- **Integer audio.** Arrays of 16- or 32-bit integer samples are scaled to [-1, 1]; float arrays are used as they are.
- **DC offset.** The Demucs stage normalises like demucs' own CLI, but splits the mixture's DC offset evenly across the stems instead of adding all of it to every stem, so the stems still sum to the mixture.
- **Licences.** aim-sep is MIT (see [LICENSE](LICENSE)). Demucs is also MIT. SAM Audio and its weights are under Meta's SAM License, which aim-sep does not change; check it fits your use.

## Development

With the virtual environment and PyTorch from steps 1 to 3 above (on a Mac, use the Mac steps, then `uv pip install -e ".[dev]"`):

```
git clone https://github.com/Shash976/aim-music-source-separation.git
cd aim-music-source-separation
pip install -e ".[dev]"
pytest
```

The tests use stand-in models for routing, shapes and lengths, plus one test (`-m demucs`) that runs the real htdemucs_6s on CPU. Run `pytest -m "not demucs"` to skip it.
