"""Isolated Windows TinyASR experiment. Only --setup builds from local downloads."""

import argparse
import ctypes
import gzip
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
import zipfile
from pathlib import Path

from session_pipeline.discovery import SUPPORTED_AUDIO_EXTENSIONS
from session_pipeline.models import sha256_file

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work"
LOCAL = WORK / "tinyasr-local-v2"
RUNS = WORK / "tinyasr-runs"
BRIDGE = Path(__file__).with_suffix(".rs")
REVISION = "8bdecc4d2bdd3eb53f3c7961372f8b102ea86dd0"
ARCHIVE_SHA = "3b64beca43c6aa93a31345eb9f8326e9a7159f95b267c60988cc3a87c21c347f"
MODEL_REVISION = "fd84d0d9d53869464859e521b7e783ddae89f056"
WEIGHTS = {
    "fa.tzf": (
        "88dce8f9af55e337f325834222808017fe5764a35e5a8ac52375b4779808e71f",
        "a80a02ad9ebf8d07b44ab748f7117a76406dab060b4db24d919095e4aab18d8e",
    ),
    "silero_vad.onnx": (
        "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
        "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    ),
}
RUST = "rustc 1.91.1 (ed61e7d7e 2025-11-07)"
RATE = 16000


def verify(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path.name}")


def setup():
    """Build the dependency-free upstream std library and the bridge locally."""
    if LOCAL.exists():
        raise FileExistsError(LOCAL)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        target = Path(tmp) / "build"
        target.mkdir()
        build_runtime(target)
        target.rename(LOCAL)


def build_runtime(directory):
    archive = WORK / "tinyasr-source.zip"
    verify(archive, ARCHIVE_SHA)
    compiler = subprocess.check_output(["rustc", "-Vv"], text=True).splitlines()
    if compiler[0] != RUST or "host: x86_64-pc-windows-gnu" not in compiler:
        raise ValueError("requires Rust 1.91.1 x86_64-pc-windows-gnu")
    for name, (packed, unpacked) in WEIGHTS.items():
        source = WORK / f"tinyasr-{name}.gz"
        verify(source, packed)
        with gzip.open(source) as stream, (directory / name).open("xb") as target:
            shutil.copyfileobj(stream, target)
        verify(directory / name, unpacked)

    prefix = f"tinyasr-{REVISION}/"
    with zipfile.ZipFile(archive) as source:
        for entry in source.namelist():
            if entry.startswith(prefix + "src/") or entry in {
                prefix + "LICENSE", prefix + "LICENSE-EXCEPTION.md"
            }:
                source.extract(entry, directory)
    library = directory / "libtinyasr.rlib"
    flags = ["rustc", "--edition", "2024", "-C", "opt-level=3", "-C", "target-cpu=native"]
    subprocess.run([
        *flags, "--crate-name", "tinyasr", "--crate-type", "rlib", "--cfg", 'feature="std"',
        "-C", "codegen-units=1", directory / prefix / "src/lib.rs", "-o", library,
    ], check=True)
    exe = directory / "runner.exe"
    subprocess.run([
        *flags, "-C", "lto=thin", "--extern", f"tinyasr={library}", BRIDGE, "-o", exe,
    ], check=True)
    receipt = {"revision": REVISION, "rustc": compiler[0], "bridge": sha256_file(BRIDGE),
               "exe": sha256_file(exe)}
    (directory / "build.json").write_text(json.dumps(receipt), encoding="utf-8")


def provenance():
    build = json.loads((LOCAL / "build.json").read_text(encoding="utf-8"))
    if build["revision"] != REVISION or build["rustc"] != RUST:
        raise ValueError("unexpected build revision")
    verify(BRIDGE, build["bridge"])
    verify(LOCAL / "runner.exe", build["exe"])
    files = {}
    for name, (packed, unpacked) in WEIGHTS.items():
        path = LOCAL / name
        verify(path, unpacked)
        files[name] = {"sha256": unpacked, "gzip_sha256": packed, "bytes": path.stat().st_size}
    return {"engine": "TinyASR", "build": build, "model_revision": MODEL_REVISION,
            "model_repo": "TelegramMessenger/TinyASR", "files": files}


def parse(data, duration):
    """Preserve native words, including punctuation and join flags, without normalization."""
    lines = data.decode("utf-8").split("\n")
    if lines.pop() or not lines:
        raise ValueError("truncated runner output")
    end, version, load, inference = lines.pop().split("\t")
    times = (float(load), float(inference))
    if end != "END" or version != "10" or not all(0 < t < math.inf for t in times):
        raise ValueError("invalid runner footer")
    segments = []
    words = []
    previous = 0.0
    # Native f32 times can round up at the padded 40 ms boundary.
    limit = max(duration + 0.04, ctypes.c_float(duration + 0.04).value)
    for line in lines:
        if not line:
            if not words:
                raise ValueError("empty native piece")
            segments.append({"words": words})
            words = []
            continue
        start, stop, join, text = line.split("\t", 3)
        start, stop = float(start), float(stop)
        if not previous <= start < stop <= limit:
            raise ValueError("invalid native word time")
        if join not in {"true", "false"} or not text:
            raise ValueError("invalid native word")
        words.append({"text": text, "start": start, "end": stop, "join": join == "true"})
        previous = stop
    if words:
        raise ValueError("unterminated native piece")
    return segments, {"model_load_s": times[0], "inference_s": times[1]}


def render(segments):
    result = []
    for segment in segments:
        for word in segment["words"]:
            if result and not word["join"]:
                result.append(" ")
            result.append(word["text"])
    return "".join(result)


def peak_bytes(handle):
    # PROCESS_MEMORY_COUNTERS (Windows x64), PeakWorkingSetSize at offset 8.
    counters = (ctypes.c_size_t * 9)()
    size = ctypes.sizeof(counters)
    if not ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(handle), counters, size):
        raise ctypes.WinError()
    return counters[1]


def execute(command):
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith("TINYASR_") and k.upper() != "INT8_DOT"}
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env) as proc:
        output, errors = proc.communicate()
        if proc.returncode:
            raise RuntimeError(f"{Path(command[0]).name} exit {proc.returncode}")
        return output, peak_bytes(proc._handle), errors.decode("utf-8", errors="replace")


def check_local(path):
    root = path.absolute().anchor
    if root.startswith("\\\\") or ctypes.windll.kernel32.GetDriveTypeW(root) not in (2, 3, 5, 6):
        raise ValueError("expected a local drive")


def transcribe(source, threads):
    started = time.perf_counter()
    check_local(source)
    if source.is_symlink() or not source.is_file():
        raise ValueError("expected a local file")
    check_local(source.resolve(strict=True))
    original = sha256_file(source)
    metadata = provenance()
    RUNS.mkdir(parents=True, exist_ok=True)
    if RUNS.resolve() != RUNS:
        raise ValueError("unexpected output directory redirect")
    with tempfile.TemporaryDirectory(dir=RUNS) as tmp:
        pcm = Path(tmp) / "audio.f32"
        prep = time.perf_counter()
        _, ff_peak, decode_warnings = execute([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning", "-xerror",
            "-protocol_whitelist", "file", "-i", source.resolve(), "-map", "0:a:0",
            "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-n", pcm,
        ])
        preparation = time.perf_counter() - prep
        size = pcm.stat().st_size
        if not size or size % 4:
            raise ValueError("empty or incomplete PCM")
        duration = size / (4 * RATE)
        data, native_peak, engine_warnings = execute([
            LOCAL / "runner.exe", LOCAL / "fa.tzf", LOCAL / "silero_vad.onnx", pcm, str(threads),
        ])
        segments, metrics = parse(data, duration)
        text = render(segments)
        verify(source, original)
        provenance()
        words = [w for s in segments for w in s["words"]]
        warnings = [message for message in (decode_warnings, engine_warnings) if message]
        if not words:
            warnings.append("no words recognized")
        if words and words[-1]["end"] > duration:
            warnings.append("last timestamp extends into the padded final frame")
        out = Path(tmp) / "complete"
        out.mkdir()
        (out / "transcript.txt").write_bytes(text.encode("utf-8"))
        wall = time.perf_counter() - started
        metrics.update({
            "audio_s": duration, "preparation_s": preparation, "wall_before_json_s": wall,
            "rtf": metrics["inference_s"] / duration,
            "throughput": duration / metrics["inference_s"],
            "peak_working_set_bytes": {
                "ffmpeg": ff_peak, "tinyasr": native_peak,
                "python_process_to_date": peak_bytes(ctypes.windll.kernel32.GetCurrentProcess()),
            },
            "segments": len(segments), "words": len(words), "timed_words": len(words),
            "word_span_s": sum(w["end"] - w["start"] for w in words),
        })
        result = {
            "format": "tinyasr-experiment-v1", "source": source.name, "source_sha256": original,
            "engine_api": 10, "provenance": metadata, "warnings": warnings, "metrics": metrics,
            "config": {"language": "fa", "threads": threads, "beam": 4, "rate": RATE,
                       "pcm": "mono f32le", "vad": "silero", "tinypar": False},
            "native_segments": segments, "text": text,
        }
        (out / "transcript.json").write_text(
            json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8"
        )
        return out.rename(RUNS / f"{original[:16]}-{uuid.uuid4().hex}")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, nargs="?")
    cli.add_argument("--setup", action="store_true")
    cli.add_argument("--threads", type=int, default=8)
    args = cli.parse_args(argv)
    if args.setup:
        if args.input:
            cli.error("--setup cannot process audio")
        setup()
        return 0
    source = args.input
    if not source or not 1 <= args.threads <= 64:
        cli.error("provide a local audio file or directory and 1–64 threads")
    try:
        check_local(source)
        check_local(source.resolve(strict=True))
    except (OSError, ValueError) as error:
        cli.error(str(error))
    if source.is_symlink():
        cli.error("symlink inputs are unsupported")
    files = [source]
    if source.is_dir():
        files = sorted(p for p in source.iterdir() if p.is_file() and not p.is_symlink()
                       and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS)
    if not files:
        cli.error("no supported audio files")
    failures = 0
    for path in files:
        try:
            started = time.perf_counter()
            out = transcribe(path, args.threads)
            elapsed = time.perf_counter() - started
            print(f"{path.name}: {out} (total {elapsed:.6f} s)", flush=True)
        except (OSError, ValueError, RuntimeError, KeyError) as error:
            print(f"{path.name}: {error}", file=sys.stderr)
            failures += 1
    return int(failures > 0)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())
