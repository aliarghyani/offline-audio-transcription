"""Offline preprocessing regression tests: no model construction or inference."""

from __future__ import annotations

import socket
import wave
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
from faster_whisper.audio import decode_audio
from faster_whisper.feature_extractor import FeatureExtractor

from session_pipeline import asr_memory, asr_retry


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def blocked(*args, **kwargs):
        pytest.fail("network requested by preprocessing test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)


@pytest.mark.parametrize(
    "size,padding",
    [(n, p) for n in (1, 80, 159, 160, 161, 4799, 4800, 4801, 160007)
     for p in (0, 160) if n + p >= 160],
)
def test_features_match_pinned_extractor_at_boundaries(tmp_path, monkeypatch, size, padding):
    monkeypatch.setattr(asr_memory, "BLOCK_FRAMES", 31)
    original = FeatureExtractor(feature_size=128)
    audio = np.random.default_rng(52).normal(0, 0.1, size).astype(np.float32)
    # A quiet/loud transition across a tile verifies the *global* dynamic-range floor.
    audio[: size // 2] *= 1e-6
    expected = original(audio, padding=padding)
    maps = []
    try:
        result = asr_memory.DiskFeatureExtractor(original, tmp_path, maps)(audio, padding)
        assert isinstance(result, np.memmap)
        assert result.shape == expected.shape
        np.testing.assert_allclose(result, expected, rtol=0, atol=5e-7)
    finally:
        for mapped in maps:
            mapped._mmap.close()


def test_two_hour_preprocessing_has_bounded_fft_work(tmp_path, monkeypatch):
    """Virtual synthetic waveform avoids a giant fixture; all 7579 seconds are tiled."""
    class Silence:
        def __len__(self):
            return 7579 * 16000 + 123

        def __getitem__(self, indices):
            return np.zeros(len(indices), dtype=np.float32)

    original = FeatureExtractor(feature_size=2)
    calls = []

    def fft(windows, **kwargs):
        calls.append(windows.shape)
        assert windows.shape[1] <= asr_memory.BLOCK_FRAMES
        assert windows.shape[2] == 400
        return np.zeros((*windows.shape[:2], 201), dtype=np.complex64)

    monkeypatch.setattr(np.fft, "rfft", fft)
    maps = []
    try:
        result = asr_memory.DiskFeatureExtractor(original, tmp_path, maps)(Silence())
        expected_frames = (len(Silence()) + 160) // 160
        assert result.shape == (2, expected_frames)
        assert sum(shape[1] for shape in calls) == expected_frames
        assert len(calls) > 250
        np.testing.assert_array_equal(result, np.float32(-1.5))
    finally:
        for mapped in maps:
            mapped._mmap.close()


@pytest.mark.parametrize("rate,channels", [(16000, 1), (44100, 2), (48000, 1)])
def test_stream_decode_is_sample_identical_and_source_unchanged(tmp_path, rate, channels):
    source = tmp_path / "synthetic.wav"
    samples = np.random.default_rng(52).integers(
        -32000, 32000, (rate * 2 + 17, channels), dtype=np.int16
    )
    with wave.open(str(source), "wb") as output:
        output.setnchannels(channels)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.tobytes())
    before = source.read_bytes(), source.stat().st_mtime_ns
    destination = tmp_path / "decoded.f32"
    asr_memory.decode_to_disk(source, destination, 16000)
    np.testing.assert_array_equal(np.fromfile(destination, np.float32), decode_audio(str(source)))
    assert before == (source.read_bytes(), source.stat().st_mtime_ns)


@dataclass
class Word:
    start: float
    end: float
    word: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word]


class SyntheticEngine:
    def __init__(self, directory, fail=None):
        self._session_asr_scratch = directory
        self.feature_extractor = FeatureExtractor(feature_size=128)
        self.model = SimpleNamespace(compute_type="int8")
        self.fail = fail

    def transcribe(self, audio, **settings):
        assert isinstance(audio, np.memmap)
        assert settings["language"] == "fa"
        assert settings["condition_on_previous_text"] is True
        assert settings["vad_filter"] is False
        features = self.feature_extractor(audio)
        assert features.shape[0] == 128

        def segments():
            # Access late to catch premature mapping closure before lazy consumption.
            assert np.isfinite(features[:, -1]).all()
            yield Segment(0, 0.1, "one", [Word(0, 0.1, "one")])
            if self.fail:
                raise self.fail
            yield Segment(0.1, 0.2, "two", [Word(0.1, 0.2, "two")])

        return segments(), SimpleNamespace(duration=len(audio) / 16000, language="fa")


def test_single_decoder_offsets_order_and_cleanup(tmp_path, tiny_wav):
    engine = SyntheticEngine(tmp_path / "scratch")
    original = engine.feature_extractor
    checkpoints = []
    segments, diagnostics = asr_retry.transcribe_clip(
        engine, tiny_wav, 123.0, checkpoint=lambda rows: checkpoints.append(len(rows))
    )
    assert [s["text"] for s in segments] == ["one", "two"]
    assert [s["start"] for s in segments] == [123.0, 123.1]
    assert [s["end"] for s in segments] == [123.1, 123.2]
    assert [s["words"][0]["start"] for s in segments] == [123.0, 123.1]
    assert checkpoints == [1, 2]
    assert diagnostics["preprocessing"] == asr_memory.PREPROCESSING
    assert engine.feature_extractor is original
    assert not list(engine._session_asr_scratch.iterdir())


@pytest.mark.parametrize("operation", ["decode", "fft", "iterator", "checkpoint"])
def test_real_allocation_failures_propagate_and_cleanup(
    tmp_path, tiny_wav, monkeypatch, operation
):
    failure = MemoryError("synthetic allocation exhausted")
    engine = SyntheticEngine(tmp_path / "scratch", failure if operation == "iterator" else None)
    original = engine.feature_extractor

    def fail(*args, **kwargs):
        raise failure

    if operation == "decode":
        monkeypatch.setattr(asr_memory, "decode_to_disk", fail)
    if operation == "fft":
        monkeypatch.setattr(np.fft, "rfft", fail)
    with pytest.raises(MemoryError, match="ASR memory allocation failed") as error:
        asr_retry.transcribe_clip(
            engine, tiny_wav, 0, checkpoint=fail if operation == "checkpoint" else None
        )
    assert error.value.__cause__ is failure
    assert "synthetic allocation exhausted" in str(error.value)
    if operation == "fft":
        assert "during log-Mel preprocessing." in str(error.value)
    assert engine.feature_extractor is original
    assert not list(engine._session_asr_scratch.iterdir())


def test_disk_error_is_a_genuine_failure(tmp_path, tiny_wav, monkeypatch):
    engine = SyntheticEngine(tmp_path / "scratch")

    def fail(*args):
        raise OSError("scratch disk full")

    monkeypatch.setattr(asr_memory, "decode_to_disk", fail)
    with pytest.raises(OSError, match="disk full"):
        asr_retry.transcribe_clip(engine, tiny_wav, 0)
    assert not list(engine._session_asr_scratch.iterdir())


@pytest.mark.parametrize(
    "error,allocation",
    [(RuntimeError("mkl_malloc: failed to allocate memory"), True),
     (RuntimeError("std::bad_alloc"), True), (RuntimeError("bad model"), False)],
)
def test_native_runtime_errors_remain_failures(tmp_path, tiny_wav, error, allocation):
    engine = SyntheticEngine(tmp_path / "scratch", error)
    with pytest.raises(MemoryError if allocation else RuntimeError) as caught:
        asr_retry.transcribe_clip(engine, tiny_wav, 0)
    if allocation:
        assert caught.value.__cause__ is error
    else:
        assert caught.value is error
    assert not list(engine._session_asr_scratch.iterdir())


def test_local_engine_preserves_model_settings_and_enables_bounded_path(tmp_path, monkeypatch):
    import faster_whisper

    path = tmp_path / asr_retry.MODEL["asr"]["revision"]
    monkeypatch.setattr(asr_retry, "local_model_path", lambda root, role: path)
    calls = []

    def construct(*args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(model=SimpleNamespace(compute_type="int8"))

    monkeypatch.setattr(faster_whisper, "WhisperModel", construct)
    engine = asr_retry.local_engine(tmp_path)
    assert calls == [((str(path),), {
        "device": "cpu", "compute_type": "int8", "cpu_threads": 8, "num_workers": 1,
        "local_files_only": True, "use_auth_token": False,
    })]
    assert engine._session_asr_scratch == tmp_path / "work" / ".asr-scratch"

    def exhausted(*args, **kwargs):
        raise MemoryError("model does not fit")

    monkeypatch.setattr(faster_whisper, "WhisperModel", exhausted)
    with pytest.raises(MemoryError, match="large-v3 model loading"):
        asr_retry.local_engine(tmp_path)
