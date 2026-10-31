# Phase 5.2: long-audio ASR memory investigation

## Evidence and limits

Read-only inspection of Session 5 (`s-a51199280dde4799369f`) confirmed FULL stopped
at ASR, after INGEST and INTEGRITY succeeded. The saved error is a MemoryError for
`(1, 757926, 201)` complex128: 2,437,490,016 bytes, or 2.27009 GiB. No historical
Python traceback or memory-pressure measurement was saved. This work did not run
real ASR, alignment, or diarization, or decode any real recording for investigation.

The actual call path, verified against repository and installed source, is:

1. `workflow.LocalStages.asr` -> `raw_asr.execute` -> `asr_retry.transcribe_clip`.
2. `faster_whisper.transcribe.WhisperModel.transcribe` decodes a filename with
   `faster_whisper.audio.decode_audio`, then calls `self.feature_extractor(audio)`
   **before** returning its lazy segment iterator. This is the sequential API;
   VAD is disabled in the approved decode settings.
3. `faster_whisper.feature_extractor.FeatureExtractor.__call__` prepares the entire
   waveform and calls `FeatureExtractor.stft`. It casts the STFT to complex64 only
   **after** that call returns.
4. `FeatureExtractor.stft` reflect-pads, forms a strided full-recording frame view,
   materializes `input_array * window_`, and calls `np.fft.rfft` on its last axis.
5. `numpy.fft._pocketfft.rfft` -> `_raw_fft` allocates the output with
   `empty_like(... shape=..., dtype=out_dtype)` before invoking the FFT ufunc.

With a 400-sample FFT, 160-sample hop, and 16 kHz sampling, the layout is
`(1, floor(padded_audio_samples / 160) + 1, 201)`. The time dimension grows at
100 frames/second. This is an avoidable whole-recording STFT allocation, rather
than Whisper encoder batching or VAD. The saved shape and byte count match that
allocation exactly. The precise decoded sample count cannot be recovered from
container duration alone (AAC trimming/padding also matters).

Important historical limitation: the currently installed packages report
faster-whisper 1.2.1, NumPy 2.4.6, PyAV 18.1.0, and CTranslate2 4.8.2. An instrumented
synthetic call through the installed extractor produced float32 FFT input and
complex64 output. Thus the current code verifies the allocation site and linear
growth, but does **not** reproduce the historical complex128 dtype. The failed
receipt does not record the NumPy implementation/version used by that process.
We cannot establish why that particular process used complex128 or its exact
RAM/pagefile pressure. No dependency was changed to resolve this discrepancy.

The original decoder accumulates s16 samples in BytesIO and converts the full
recording to float32 with a further division buffer. The extractor additionally
uses `waveform.dtype is not np.float32` (an identity comparison that copies even
float32 arrays), trailing padding, center padding, window multiplication, FFT,
complex64 cast, magnitudes, Mel, and log-Mel arrays. Several large temporaries can
coexist. The full-audio allocations are an established defect; host pressure may
contribute, but its historical contribution is unknown. Earlier `mkl_malloc`
failures have no established common cause with this error.

## Fix and compatibility

`asr_memory.py` supplies preprocessing to the existing sequential decoder:

- Stream PyAV output into a float32 scratch file, reusing the pinned decoder's
  frame grouping, invalid-frame handling, resampler flush, s16 format, mono
  downmix, 16 kHz rate, and `/32768` scaling. No whole-recording BytesIO or float
  conversion array is created. Multi-rate/stereo synthetic WAVs are sample-identical
  to upstream decoding.
- Map audio and features from files under private ignored `work/.asr-scratch/`.
  Each FFT has at most 3000 frames. Include the exact halo samples for centered
  windows, reflect only at recording ends, and preserve trailing zero padding
  and upstream's dropped final STFT frame. Each output frame is written once.
- First store log-Mel tiles and obtain one global maximum; then apply the same
  global floor and normalization in tiles. Independent tile maxima would change
  model inputs and are deliberately avoided.
- Consume the original single segment iterator with the mapped full timeline.
  Whisper's seeking, 30-second context, previous tokens, word timestamps, decode
  options, large-v3 revision, CPU INT8, and Persian language remain unchanged.
  No new speech segmentation, overlap ownership, text deduplication, or timestamp
  stitching is introduced. Retry still adds its existing absolute clip offset.
- Close the iterator and every mapping, restore the original extractor, and
  remove this call's scratch directory even on failure. Explicitly release the
  retry engine between stages, matching existing ASR/alignment/diarization cleanup.

Previously the failing FFT alone needed 2.27 GiB at the recorded dtype; a float32
windowed input at that frame count needs another approximately 1.13 GiB. A tile
needs at most 4,800,000 bytes of windowed float32 input and 9,648,000 bytes of
complex128 FFT output (half that output size for complex64). Other temporary
arrays are tile-sized. Audio/features use O(duration) **disk/virtual address
space**, rather than O(duration) anonymous preprocessing arrays. OS mapped-file
pages are pageable; this is not a fixed RSS cap. Model/native workspace, token
history, and transcript/checkpoint data are not made constant-memory by this fix.

Session 5 should require approximately 0.82 GiB of scratch audio plus 128-bin
features, with additional free disk margin. File I/O and two feature passes can
add latency; no real inference performance was measured. Abrupt process/power
termination can leave private scratch directories; they are never completion
evidence and a later attempt creates a unique directory. This change does not
delete historical scratch or other session data.

Synthetic features match upstream within 5e-7 absolute tolerance across short
signals, non-hop-aligned tails, internal tile boundaries, and quiet/loud transitions.
BLAS tiling can introduce small floating-point differences; acoustic equivalence
and real Session 5 completion have not been measured. No segmentation accuracy
trade-off is introduced. Whole-session diarization still reads a complete PCM
waveform and loads its own segmentation/embedding pipeline: that independent
memory risk is outside this ASR repair. Alignment uses bounded unit audio and a
single alignment model. The workflow runs stages sequentially, without intentional
cross-stage model overlap; native allocators may retain cached memory after cleanup.

Semantic model/decode fingerprints and all lineage schemas remain unchanged,
because sample stream, frame geometry, normalization and decoding contracts are
preserved. `disk-backed-log-mel-v1` is recorded in new native-output diagnostics.
Existing native/canonical ASR remains reusable, and downstream artifact checksums
and parent validation are unchanged. No existing artifact is rewritten by this fix.

## Failures and resume

Python allocation errors and recognized native allocation RuntimeErrors retain
their exception causes and fail with ASR operation/recovery guidance. This does
not turn unrelated RuntimeErrors into memory diagnoses. Native process aborts
cannot be converted to Python exceptions; the existing stale-RUNNING recovery
remains applicable. Scratch disk/decode errors remain genuine failures. No model,
precision, or pagefile fallback is attempted. Partial segments never become a
completed native/canonical output after an allocation failure.

Repeat the original command manually from the repository root:

```powershell
uv run --offline --no-sync session-pipeline transcribe .\sessions\session5.m4a --profile full
```

INGEST rechecks the immutable source; valid INTEGRITY is reused without another
decode integrity run. Failed initial ASR restarts; subsequent stages retain their
existing contracts and FULL's human speaker-identity gate. This development work
leaves Session 5 in its saved FAILED-at-ASR state.

## Verification

`tests/test_asr_memory.py` covers bounded FFT dimensions over virtual 7579-second
audio (mocked FFT, no inference), real synthetic feature equivalence, streamed
sample equivalence, global normalization, absolute offsets and ordered segments,
lazy mapping lifetime, scratch cleanup, disk failures, allocation failures during
decode/FFT/iterator/checkpoint, native error classification, and unchanged local
model constructor settings. No real models are instantiated or downloaded.

`tests/test_workflow.py` additionally exercises real ASR publication with a
synthetic model, failure then resume for FAST/QUALITY/FULL, byte-identical upstream
parents/source, unchanged fingerprints/lineage, and completed-ASR reuse without
model loading. Existing full-pipeline synthetic acceptance tests remain applicable.

Executed offline validation: `uv lock --check --offline` PASS;
`uv run --offline --no-sync pytest -q` PASS (330 tests);
`uv run --offline --no-sync ruff check .` PASS; `git diff --check` PASS.
Read-only recomputation also confirmed Session 5's saved INTEGRITY receipt is
reusable under the current workflow fingerprint. A private before/after SHA-256 inventory
of 3079 pre-existing files under sessions, outputs, work, exports, and
reference_transcripts found zero modified or missing files. The four failed Ravaq
episodes and all existing workflow metadata were left untouched.
