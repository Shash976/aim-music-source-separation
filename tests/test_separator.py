import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from aim_sep import Separator, _mac
from aim_sep._audio import overlap_add, resample
from aim_sep._sam import SamStage

SOURCES_6S = ["drums", "bass", "other", "vocals", "guitar", "piano"]


class FakeDemucs:
    """Returns stem i as a constant (i + 1) / 10, so outputs show their route."""

    def __init__(self, sources=SOURCES_6S):
        self.sources = list(sources)
        self.samplerate = 44100
        self.channels = 2
        self.calls = 0

    def value(self, name):
        return (self.sources.index(name) + 1) / 10

    def __call__(self, wav, sr):
        self.calls += 1
        n = resample(wav[:1], sr, self.samplerate).shape[-1]
        return {s: torch.full((2, n), self.value(s)) for s in self.sources}


class FakeSam:
    """Identity separator that records what it was asked."""

    samplerate = 48000

    def __init__(self):
        self.calls = []

    def __call__(self, mono, prompt):
        assert mono.ndim == 1
        self.calls.append((prompt, round(mono.mean().item(), 3)))
        return mono.clone()


def make(sources=SOURCES_6S):
    return Separator(demucs=FakeDemucs(sources), sam=FakeSam(), device="cpu")


def test_routing():
    sep = make()
    assert set(sep.demucs_stems) == {"drums", "bass", "vocals", "guitar", "piano"}
    assert sep.route("piano") == "piano"
    assert sep.route(" Drums ") == "drums"
    assert sep.route("violin") == "other"
    assert sep.route("Flute") == "other"


def test_sam_model_short_names():
    from aim_sep.separator import resolve_sam_model

    assert resolve_sam_model("small") == "facebook/sam-audio-small"
    assert resolve_sam_model("Large-TV") == "facebook/sam-audio-large-tv"
    assert resolve_sam_model("facebook/sam-audio-base") == "facebook/sam-audio-base"
    assert resolve_sam_model("C:/models/my-sam") == "C:/models/my-sam"


def test_routing_follows_the_demucs_model():
    sep = make(["drums", "bass", "other", "vocals"])  # 4-stem htdemucs
    assert sep.route("piano") == "other"
    assert sep.route("vocals") == "vocals"


def test_separate_routes_through_demucs_then_sam():
    sep = make()
    mix = np.random.default_rng(0).standard_normal((2, 44100 * 2)).astype(np.float32)
    stems, sr = sep.separate(mix, ["piano", "violin", "Flute"], sr=44100)

    demucs = sep.demucs
    assert sep.sam.calls == [
        ("piano", demucs.value("piano")),
        ("violin", demucs.value("other")),
        ("flute", demucs.value("other")),
    ]
    assert list(stems) == ["piano", "violin", "Flute"]
    assert np.median(stems["piano"]) == pytest.approx(demucs.value("piano"), abs=1e-4)
    assert np.median(stems["violin"]) == pytest.approx(demucs.value("other"), abs=1e-4)
    assert demucs.calls == 1  # one Demucs pass for all targets


@pytest.mark.parametrize("sr", [16000, 22050, 44100, 48000])
@pytest.mark.parametrize("layout", ["mono", "channels_first", "channels_last"])
def test_output_is_mono_float32_at_input_rate_and_length(sr, layout):
    n = int(sr * 1.37)
    x = np.random.default_rng(1).standard_normal((2, n)).astype(np.float32)
    x = {"mono": x[0], "channels_first": x, "channels_last": x.T}[layout]
    stems, out_sr = make().separate(x, ["bass", "cello"], sr=sr)
    assert out_sr == sr
    for est in stems.values():
        assert est.dtype == np.float32
        assert est.shape == (n,)


def test_file_input(tmp_path):
    path = tmp_path / "mix.wav"
    sf.write(path, np.zeros((22050, 2), dtype=np.float32) + 0.01, 22050)
    stems, sr = make().separate(path, "piano")
    assert sr == 22050
    assert list(stems) == ["piano"]
    assert stems["piano"].shape == (22050,)


def test_repeated_prompts_run_sam_once():
    sep = make()
    stems, _ = sep.separate(np.zeros(4410, dtype=np.float32), ["Piano", "piano", "piano"], sr=44100)
    assert list(stems) == ["Piano", "piano"]
    assert [p for p, _ in sep.sam.calls] == ["piano"]
    assert stems["Piano"] is not stems["piano"]


def test_integer_pcm_is_scaled():
    sep = make()
    x = np.full(4410, 16384, dtype=np.int16)  # half of int16 full scale
    sep.separate(x, ["piano"], sr=44100)
    # FakeDemucs ignores its input, so check the loader directly
    from aim_sep._audio import load_audio

    wav, _ = load_audio(x, sr=44100)
    assert wav.max().item() == pytest.approx(0.5)
    wav, _ = load_audio(torch.from_numpy(x.astype(np.int32) * 65536), sr=44100)
    assert wav.max().item() == pytest.approx(0.5)


def test_bad_sam_chunk_settings():
    with pytest.raises(ValueError):
        SamStage(object(), SimpleNamespace(audio_sampling_rate=48000), chunk_seconds=0)
    with pytest.raises(ValueError):
        SamStage(object(), SimpleNamespace(audio_sampling_rate=48000), overlap_seconds=-1)


def test_bad_arguments():
    sep = make()
    x = np.zeros(1000, dtype=np.float32)
    with pytest.raises(ValueError):
        sep.separate(x, [], sr=44100)
    with pytest.raises(ValueError):
        sep.separate(x, ["piano", "  "], sr=44100)
    with pytest.raises(ValueError):
        sep.separate(x, ["piano"])  # array without sr
    with pytest.raises(ValueError):
        sep.separate(np.zeros(0, dtype=np.float32), ["piano"], sr=44100)


def test_overlap_add_identity_is_exact():
    x = torch.randn(10_000)
    y = overlap_add(x, chunk=3000, overlap=500, fn=lambda seg: seg)
    assert y.shape == x.shape
    assert torch.allclose(y, x, atol=1e-6)


def test_overlap_add_fixes_chunk_lengths():
    x = torch.randn(7001)
    y = overlap_add(x, chunk=2000, overlap=300,
                    fn=lambda seg: torch.cat([seg, torch.zeros(3)]))
    assert torch.allclose(y, x, atol=1e-6)
    y = overlap_add(x, chunk=None, overlap=0, fn=lambda seg: seg[:-5])
    assert y.shape == x.shape


def test_sam_stage_matches_sam_audio_api():
    """SAM Audio's processor wants (channels, time) tensors at its own rate and
    returns result.target as a list of 1-D tensors, one per batch item."""
    rate = 48000

    class Batch:
        def __init__(self, audio):
            self.audio = audio

        def to(self, device):
            return self

    class Processor:
        audio_sampling_rate = rate

        def __init__(self):
            self.calls = []

        def __call__(self, descriptions, audios):
            assert len(audios) == 1 and audios[0].ndim == 2 and audios[0].shape[0] == 1
            self.calls.append(descriptions[0])
            return Batch(audios[0])

    class Model:
        def separate(self, batch, predict_spans, reranking_candidates):
            target = batch.audio[0] * 0.5
            return SimpleNamespace(target=[torch.cat([target, torch.zeros(7)])])

    proc = Processor()
    stage = SamStage(Model(), proc, chunk_seconds=1.0, overlap_seconds=0.1)
    x = torch.randn(int(rate * 2.5))
    y = stage(x, "violin")
    assert y.shape == x.shape
    assert torch.allclose(y, x * 0.5, atol=1e-6)
    assert proc.calls == ["violin"] * 3  # 2.5 s in 1 s chunks with overlap


@pytest.mark.parametrize("cuda, mps, expected", [
    (True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")])
def test_default_device(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert Separator(demucs=FakeDemucs(), sam=FakeSam()).device.type == expected


def test_mac_placeholders_are_temporary(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(_mac, "_OPTIONAL", {"aim_sep_missing": {"aim_sep_missing.ops": ["Thing"]}})
    with _mac.sam_audio_imports():
        thing = importlib.import_module("aim_sep_missing.ops").Thing
    with pytest.raises(RuntimeError, match="not available"):
        thing()
    assert not any(m.startswith("aim_sep_missing") for m in sys.modules)


def test_mac_placeholders_cover_missing_names(monkeypatch):
    """xformers 0.0.36 imports fine but has no AttentionBias."""
    package, ops = ModuleType("aim_sep_old"), ModuleType("aim_sep_old.ops")
    monkeypatch.setitem(sys.modules, "aim_sep_old", package)
    monkeypatch.setitem(sys.modules, "aim_sep_old.ops", ops)
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(_mac, "_OPTIONAL", {"aim_sep_old": {"aim_sep_old.ops": ["Thing"]}})
    with _mac.sam_audio_imports():
        assert importlib.import_module("aim_sep_old.ops").Thing
    # Code that imported the real package earlier must keep sharing it.
    assert sys.modules["aim_sep_old"] is package
    assert sys.modules["aim_sep_old.ops"] is ops


def test_mac_placeholders_do_nothing_elsewhere(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(_mac, "_OPTIONAL", {"aim_sep_missing": {"aim_sep_missing.ops": ["Thing"]}})
    with _mac.sam_audio_imports(), pytest.raises(ImportError):
        importlib.import_module("aim_sep_missing.ops")


@pytest.mark.parametrize("options, skipped", [
    ({}, {"visual_ranker", "text_ranker", "span_predictor"}),
    ({"predict_spans": True}, {"visual_ranker", "text_ranker"}),
    ({"reranking_candidates": 4}, {"visual_ranker", "span_predictor"}),
])
def test_sam_load_skips_unused_helper_models(monkeypatch, tmp_path, options, skipped):
    seen = {}

    class Model(torch.nn.Module):
        @classmethod
        def _from_pretrained(cls, **kwargs):
            seen.update(kwargs)
            return cls()

    class Processor:
        audio_sampling_rate = 48000

        @classmethod
        def from_pretrained(cls, path):
            return cls()

    fake = ModuleType("sam_audio")
    fake.SAMAudio, fake.SAMAudioProcessor = Model, Processor
    monkeypatch.setitem(sys.modules, "sam_audio", fake)
    stage = SamStage.load(str(tmp_path), **options)
    helpers = {"visual_ranker", "text_ranker", "span_predictor"}
    assert {k for k in helpers if k in seen and seen[k] is None} == skipped
    assert stage.predict_spans == options.get("predict_spans", False)
    assert stage.reranking_candidates == options.get("reranking_candidates", 1)


@pytest.mark.demucs
def test_demucs_stems_keep_the_mixture_dc_offset():
    """The DC fix: stems carry mean / n_stems each, so their sum keeps the
    mixture's offset instead of n_stems times it (demucs' CLI behaviour)."""
    pytest.importorskip("demucs")
    from aim_sep._demucs import DemucsStage

    try:
        stage = DemucsStage.load("htdemucs_6s", device="cpu", shifts=0)
    except Exception as exc:  # no weights and no network
        pytest.skip(f"could not load htdemucs_6s: {exc}")
    rng = np.random.default_rng(0)
    dc = 0.1
    mix = torch.from_numpy(0.1 * rng.standard_normal((2, 44100 * 3)).astype(np.float32)) + dc
    stems = stage(mix, 44100)
    assert list(stems) == SOURCES_6S
    total = sum(stems.values())
    assert total.shape == mix.shape
    assert abs(total.mean().item() - dc) < 0.02
    # shifts=0 turns off demucs' random time shift, so reruns match exactly
    again = stage(mix, 44100)
    assert all(torch.equal(stems[s], again[s]) for s in SOURCES_6S)
