"""Disk-backed preprocessing for the pinned faster-whisper sequential decoder.

Only FFT work is tiled. Audio samples, the global log-Mel floor, decoder context,
and frame ownership remain those of one continuous recording.
"""

from __future__ import annotations

import contextlib
import gc
import tempfile
from pathlib import Path

BLOCK_FRAMES = 3000
PREPROCESSING = "disk-backed-log-mel-v1"


def is_allocation_failure(error: Exception) -> bool:
    return isinstance(error, MemoryError) or (
        isinstance(error, RuntimeError)
        and any(
            message in str(error).lower()
            for message in (
                "mkl_malloc", "failed to allocate memory", "std::bad_alloc", "out of memory"
            )
        )
    )


def allocation_error(operation: str, error: Exception) -> MemoryError:
    return MemoryError(
        f"ASR memory allocation failed during {operation}. Completed upstream artifacts "
        "are retained; no completed ASR is published. Close other memory-intensive "
        "processes and rerun the same command. If this repeats, inspect model/native "
        "runtime RAM use; preprocessing is disk-backed, but model memory is still required. "
        f"Original {type(error).__name__}: {error}"
    )


def decode_to_disk(source, destination, sampling_rate):
    """Use precisely the pinned decoder's resampling/grouping and s16 scaling."""
    import av
    import numpy as np
    from faster_whisper.audio import (
        _group_frames,
        _ignore_invalid_frames,
        _resample_frames,
    )

    resampler = av.audio.resampler.AudioResampler(
        format="s16", layout="mono", rate=sampling_rate
    )
    try:
        with (
            av.open(str(source), mode="r", metadata_errors="ignore") as container,
            destination.open("wb") as output,
        ):
            frames = _ignore_invalid_frames(container.decode(audio=0))
            frames = _group_frames(frames, 500000)
            for frame in _resample_frames(frames, resampler):
                samples = frame.to_ndarray().astype(np.float32)
                samples /= 32768.0
                samples.tofile(output)
    finally:
        del resampler
        gc.collect()
    if destination.stat().st_size == 0:
        raise ValueError("ASR decode produced no audio samples")


class DiskFeatureExtractor:
    def __init__(self, original, directory, maps):
        self.original = original
        self.directory = directory
        self.maps = maps

    def __getattr__(self, name):
        return getattr(self.original, name)

    def __call__(self, waveform, padding=160, chunk_length=None):
        try:
            return self.extract(waveform, padding, chunk_length)
        except (MemoryError, RuntimeError) as error:
            if not is_allocation_failure(error):
                raise
            raise allocation_error("log-Mel preprocessing", error) from error

    def extract(self, waveform, padding, chunk_length):
        import numpy as np

        if chunk_length is not None:
            raise ValueError("bounded ASR requires the unchanged default chunk length")
        n_fft, hop = self.n_fft, self.hop_length
        length = len(waveform) + padding
        frames = length // hop  # Centered STFT, then discard its last frame, as upstream.
        if length < 2 or frames < 1:
            raise ValueError("ASR audio too short for log-Mel extraction")
        features = np.memmap(
            self.directory / "features.f32", mode="w+", dtype=np.float32,
            shape=(self.mel_filters.shape[0], frames),
        )
        self.maps.append(features)
        window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
        peak = -float("inf")
        for start in range(0, frames, BLOCK_FRAMES):
            end = min(start + BLOCK_FRAMES, frames)
            # Reflect only at the global ends, including upstream's trailing zero padding.
            indices = np.arange(start * hop - n_fft // 2, (end - 1) * hop + n_fft // 2)
            indices %= 2 * (length - 1)
            indices = np.minimum(indices, 2 * (length - 1) - indices)
            samples = waveform[np.minimum(indices, len(waveform) - 1)].astype(
                np.float32, copy=False
            )
            samples[indices >= len(waveform)] = 0
            windows = np.lib.stride_tricks.sliding_window_view(samples, n_fft)[::hop]
            # Match upstream's [batch, frames, n_fft] FFT and complex64 conversion.
            spectrum = np.fft.rfft((windows * window)[None], n=n_fft, axis=-1, norm=None)
            spectrum = spectrum.transpose(0, 2, 1).squeeze(0).astype(np.complex64)
            magnitudes = np.abs(spectrum) ** 2
            mel = self.mel_filters @ magnitudes
            log_mel = np.log10(np.clip(mel, a_min=1e-10, a_max=None))
            features[:, start:end] = log_mel
            peak = max(peak, float(log_mel.max()))
        # A single recording-wide maximum is essential: per-tile normalization changes ASR.
        for start in range(0, frames, BLOCK_FRAMES):
            block = features[:, start : start + BLOCK_FRAMES]
            np.maximum(block, peak - 8.0, out=block)
            block += 4.0
            block /= 4.0
        features.flush()
        return features


@contextlib.contextmanager
def prepared_audio(engine, source: Path):
    """Keep scratch mappings alive through lazy decoding; restore/close even on failure."""
    import numpy as np

    root = engine._session_asr_scratch
    root.mkdir(parents=True, exist_ok=True)
    maps = []
    original = engine.feature_extractor
    operation = "streaming audio decode"
    with tempfile.TemporaryDirectory(prefix="asr-", dir=root) as temporary:
        directory = Path(temporary)
        try:
            audio_path = directory / "audio.f32"
            decode_to_disk(source, audio_path, original.sampling_rate)
            audio = np.memmap(audio_path, mode="r", dtype=np.float32)
            maps.append(audio)
            operation = "log-Mel preprocessing or sequential model decoding"
            engine.feature_extractor = DiskFeatureExtractor(original, directory, maps)
            yield audio
        except (MemoryError, RuntimeError) as error:
            if not is_allocation_failure(error):
                raise
            if str(error).startswith("ASR memory allocation failed"):
                raise
            raise allocation_error(operation, error) from error
        finally:
            engine.feature_extractor = original
            # Windows cannot unlink mapped files; close explicitly, including failed calls.
            for mapped in reversed(maps):
                mapped._mmap.close()
