"""Validate and publish the existing Ravaq TinyASR corpus without running ASR."""

import argparse
import hashlib
import json
import math
import re
import stat
import sys
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import median

import tinyasr

from session_pipeline.discovery import SUPPORTED_AUDIO_EXTENSIONS
from session_pipeline.models import sha256_file

COUNT = 38
FIRST = "f2de46b97c3c66db-"
DEFECT = FIRST + "7aef4a90fcc64ea78f7e585005ec81f2"
CORRECTED = (
    FIRST + "3719ef4ae6264dc3be56b3101f96d253",
    FIRST + "f19483721b244ee0be317ecc2c4af303",
)
OLD_BUILD = {
    "bridge": "accf7295a66c0556f86f091c6ff638611113304042a0a8f16a5e96913b0b6156",
    "exe": "e2d69b872111c6cc0703ff98f36aa3b06e99ca7c0e261d2ab43eae46c3bd6800",
}
FIXED_EXE = "432c93fed1bb1e53276b1a369c818df1831afd7cb502a702c314abb46ada6ba5"
CONFIG = {
    "language": "fa",
    "threads": 8,
    "beam": 4,
    "rate": 16000,
    "pcm": "mono f32le",
    "vad": "silero",
    "tinypar": False,
}
PEAKS = ("ffmpeg", "tinyasr", "python_process_to_date")
SMOKE_PREFIX = "643f8a8dc8bd9c19-"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def local(path):
    """Reject Windows junctions and other reparse points before traversing a directory."""
    info = path.lstat()
    require(
        not path.is_symlink()
        and not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        and path.resolve(strict=True) == path,
        "redirected path",
    )
    return path


def finite_float(token):
    value = float(token)
    require(math.isfinite(value), "invalid JSON number")
    return value


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def number(value):
    return type(value) in (float, int) and math.isfinite(value)


def classify(warnings, suffix):
    require(isinstance(warnings, list), "invalid warnings")
    result = []
    for warning in warnings:
        lines = warning.splitlines()
        require(bool(lines), "empty warning")
        if suffix == ".mp3" and re.fullmatch(
            r"\[mp3 @ [0-9a-fA-F]+\] Estimating duration from bitrate, this may be inaccurate",
            lines[0],
        ):
            category = "mp3_bitrate_duration_estimate"
        elif suffix == ".m4a" and re.fullmatch(
            r"\[mov,mp4,m4a,3gp,3g2,mj2 @ [0-9a-fA-F]+\] stream 0, timescale not set",
            lines[0],
        ):
            category = "m4a_missing_timescale"
        else:
            raise ValueError("unclassified warning")
        repetitions = 0
        if len(lines) > 1:
            match = re.fullmatch(r"\s*Last message repeated (\d+) times", lines[1])
            require(len(lines) == 2 and match, "unclassified warning continuation")
            repetitions = int(match[1])
        result.append({"category": category, "occurrences": 1 + repetitions})
    return result


def validate_native(doc):
    m = doc["metrics"]
    duration = m["audio_s"]
    for key in (
        "audio_s",
        "inference_s",
        "model_load_s",
        "preparation_s",
        "rtf",
        "throughput",
        "word_span_s",
    ):
        require(number(m[key]) and m[key] > 0, f"invalid {key}")
    require(
        math.isclose(m["rtf"], m["inference_s"] / duration, rel_tol=1e-12)
        and math.isclose(m["throughput"], duration / m["inference_s"], rel_tol=1e-12),
        "inconsistent inference rates",
    )
    segments = doc["native_segments"]
    require(isinstance(segments, list) and segments, "missing segments")
    count = 0
    last = 0
    span = 0
    for segment in segments:
        require(segment.keys() == {"words"}, "unexpected segment schema")
        words = segment["words"]
        require(isinstance(words, list) and words, "empty segment")
        for word in words:
            require(word.keys() == {"text", "start", "end", "join"}, "unexpected word schema")
            start, end = word["start"], word["end"]
            require(
                number(start) and number(end) and last <= start < end <= duration,
                "invalid word timestamps",
            )
            require(
                isinstance(word["text"], str)
                and word["text"].strip()
                and type(word["join"]) is bool,
                "invalid word",
            )
            count += 1
            span += end - start
            last = end
    for key, expected in (("segments", len(segments)), ("words", count), ("timed_words", count)):
        require(type(m[key]) is int and m[key] == expected, f"invalid {key}")
    require(math.isclose(span, m["word_span_s"], abs_tol=1e-8), "word span mismatch")
    require(doc["text"].strip() and tinyasr.render(segments) == doc["text"], "native text mismatch")


def validate(run, doc, source, digest, pinned, raw_txt):
    old = run.name == DEFECT
    require(
        doc.keys()
        == {
            "format",
            "engine_api",
            "source",
            "source_sha256",
            "config",
            "provenance",
            "metrics",
            "native_segments",
            "text",
            "warnings",
        },
        "unexpected document schema",
    )
    require(
        doc["format"] == "tinyasr-experiment-v1"
        and type(doc["engine_api"]) is int
        and doc["engine_api"] == 10,
        "unexpected format",
    )
    require(
        doc["source_sha256"] == digest and run.name.startswith(digest[:16] + "-"),
        "source hash mismatch",
    )
    require(
        doc["config"] == CONFIG
        and all(type(doc["config"][k]) is type(v) for k, v in CONFIG.items()),
        "unexpected configuration",
    )
    expected = pinned
    if old:
        expected = {**pinned, "build": {**pinned["build"], **OLD_BUILD}}
    require(doc["provenance"] == expected, "provenance mismatch")
    m = doc["metrics"]
    fields = {
        "audio_s",
        "inference_s",
        "preparation_s",
        "model_load_s",
        "word_span_s",
        "rtf",
        "throughput",
        "segments",
        "words",
        "timed_words",
        "peak_working_set_bytes",
    }
    fields.update({"wall_s", "wall_throughput"} if old else {"wall_before_json_s"})
    require(m.keys() == fields, "unexpected metrics schema")
    wall = m["wall_s" if old else "wall_before_json_s"]
    peaks = m["peak_working_set_bytes"]
    keys = ("ffmpeg", "tinyasr", "python") if old else PEAKS
    require(peaks.keys() == set(keys), "unexpected memory metrics")
    require(all(type(peaks[k]) is int and peaks[k] > 0 for k in keys), "invalid memory metrics")
    validate_native(doc)
    require(
        number(wall)
        and wall >= sum(m[k] for k in ("preparation_s", "inference_s", "model_load_s")),
        "invalid processing time",
    )
    if old:
        require(math.isclose(m["wall_throughput"], m["audio_s"] / wall), "invalid wall rate")
    require(raw_txt.decode("utf-8") == doc["text"], "TXT/JSON mismatch")
    return classify(doc["warnings"], source.suffix)


def select(stem, candidates):
    if stem != "Ravaq-01":
        require(len(candidates) == 1, f"{stem}: missing or ambiguous runs")
        return next(iter(candidates)), "unique"
    require(set(candidates) == {DEFECT, *CORRECTED}, "Ravaq-01: unexpected runs")
    first, second = (candidates[key] for key in CORRECTED)
    for key in ("text", "native_segments", "provenance", "config"):
        require(first[key] == second[key], "Ravaq-01: conflicting corrected runs")
    require(
        first["metrics"]["audio_s"] == second["metrics"]["audio_s"],
        "Ravaq-01: conflicting audio durations",
    )
    return min(CORRECTED), "equivalent_corrected_runs_lowest_id"


def stats(episodes):
    metrics = [e["metrics"] for e in episodes]
    totals = {
        k: sum(Decimal(str(m[k])) for m in metrics)
        for k in ("audio_s", "inference_s", "wall_before_json_s", "preparation_s", "model_load_s")
    }
    wall = [Decimal(str(m["wall_before_json_s"])) for m in metrics]
    words = sum(m["words"] for m in metrics)
    timed = sum(m["timed_words"] for m in metrics)
    warnings = Counter()
    occurrences = Counter()
    for episode in episodes:
        for entry in episode["warnings"]:
            warnings[entry["category"]] += 1
            occurrences[entry["category"]] += entry["occurrences"]
    peaks = {}
    for key in PEAKS:
        values = [m["peak_working_set_bytes"][key] for m in metrics]
        peaks[key] = {"min": min(values), "max": max(values)}
    return {
        "episodes": len(episodes),
        "totals_seconds": {k: str(v) for k, v in totals.items()},
        "inference_throughput": str(totals["audio_s"] / totals["inference_s"]),
        "processing_throughput": str(totals["audio_s"] / totals["wall_before_json_s"]),
        "processing_s": {"min": str(min(wall)), "median": str(median(wall)), "max": str(max(wall))},
        "words": words,
        "segments": sum(m["segments"] for m in metrics),
        "timed_words": timed,
        "timed_word_coverage": timed / words,
        "peak_working_set_bytes": peaks,
        "warning_entries": dict(warnings),
        "warning_occurrences": dict(occurrences),
    }


def inventory(root):
    folder = local(root / "sessions/ravaq")
    sources = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in SUPPORTED_AUDIO_EXTENSIONS:
            continue
        require(
            local(path).is_file() and path.stem not in sources,
            "invalid or duplicate audio source",
        )
        sources[path.stem] = path
    require(
        set(sources) == {f"Ravaq-{n:02}" for n in range(1, COUNT + 1)},
        "unexpected episode inventory",
    )
    hashes = {path.name: sha256_file(path) for path in sources.values()}
    require(len(set(hashes.values())) == COUNT, "duplicate audio hashes")
    return sources, hashes


def collect(root):
    for folder in ("sessions", "work", "work/tinyasr-runs"):
        local(root / folder)
    for path in (
        tinyasr.LOCAL,
        tinyasr.BRIDGE,
        tinyasr.LOCAL / "build.json",
        tinyasr.LOCAL / "runner.exe",
    ):
        local(path)
    for name in tinyasr.WEIGHTS:
        local(tinyasr.LOCAL / name)
    sources, hashes = inventory(root)
    pinned = tinyasr.provenance()
    require(pinned["build"]["exe"] == FIXED_EXE, "unexpected local executable")
    runs = root / "work/tinyasr-runs"
    grouped = defaultdict(dict)
    classifications = {}
    validated = {}
    ignored = 0
    prefixes = {h[:16] for h in hashes.values()}
    for run in sorted(runs.iterdir()):
        require(local(run).is_dir(), "invalid run directory")
        if run.name.startswith(SMOKE_PREFIX):
            ignored += 1
            continue
        require(run.name[:16] in prefixes, "unrecognized run prefix")
        try:
            path = local(run / "transcript.json")
            raw_json = path.read_bytes()
            doc = json.loads(
                raw_json.decode("utf-8"),
                object_pairs_hook=unique_object,
                parse_constant=finite_float,
                parse_float=finite_float,
            )
            name = doc["source"]
            require(name in hashes, "unmatched Ravaq run")
            stem = Path(name).stem
            txt = local(run / "transcript.txt")
            raw_txt = txt.read_bytes()
            classifications[run.name] = validate(
                run, doc, sources[stem], hashes[name], pinned, raw_txt
            )
            validated[run.name] = {"json": raw_json, "txt": raw_txt}
            grouped[stem][run.name] = doc
        except (OSError, KeyError, ValueError, TypeError, AttributeError, OverflowError) as error:
            raise ValueError(f"{run.name}: invalid run ({type(error).__name__})") from error

    episodes = []
    payloads = {}
    for stem, source in sources.items():
        candidates = grouped[stem]
        selected, reason = select(stem, candidates)
        doc = candidates[selected]
        files = {}
        for ext in ("json", "txt"):
            relative = f"{stem}/transcript.fa.{ext}"
            data = validated[selected][ext]
            payloads[relative] = data
            files[ext] = {"path": relative, "sha256": hashlib.sha256(data).hexdigest()}
        episodes.append(
            {
                "episode": stem,
                "source": source.relative_to(root).as_posix(),
                "source_sha256": hashes[source.name],
                "selected_run": selected,
                "selection": reason,
                "transcripts": files,
                "metrics": doc["metrics"],
                "warnings": classifications[selected],
                "structural_validation": "passed",
                "acoustic_verification": "unverified",
                "candidates": [
                    {
                        "run": key,
                        "warnings": classifications[key],
                        "status": (
                            "selected"
                            if key == selected
                            else "excluded_eof_defect"
                            if key == DEFECT
                            else "equivalent_corrected"
                        ),
                    }
                    for key in sorted(candidates)
                ],
            }
        )
    manifest = {
        "corpus": "ravaq-tinyasr",
        "schema_version": 1,
        "language": "fa",
        "format": "tinyasr-experiment-v1",
        "engine_api": 10,
        "provenance": pinned,
        "config": CONFIG,
        "structural_validation": "passed",
        "acoustic_verification": "unverified",
        "inventory": {
            "candidate_runs": len(classifications),
            "non_ravaq_runs": ignored,
            "duplicate_episodes": sum(len(g) > 1 for g in grouped.values()),
            "extra_runs": len(classifications) - len(episodes),
            "missing": 0,
            "invalid": 0,
            "ambiguous": 0,
        },
        "statistics": stats(episodes),
        "episodes": episodes,
    }
    payloads["manifest.json"] = (
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")
    return payloads


def verify_export(folder, payloads):
    require(local(folder).is_dir(), "missing or linked export")
    expected = set(payloads) | {str(Path(p).parent) for p in payloads if "/" in p}
    paths = set()
    for item in folder.iterdir():
        paths.add(item.name)
        if local(item).is_dir():
            paths.update(local(p).relative_to(folder).as_posix() for p in item.iterdir())
    require(paths == expected, "conflicting export inventory")
    for path, data in payloads.items():
        file = folder / path
        require(
            file.read_bytes() == data,
            f"conflicting export: {path}",
        )


def export(root, check=False):
    target = root / "exports/ravaq-tinyasr"
    require(local(target.parent).is_dir(), "invalid exports directory")
    payloads = collect(root)
    if check or target.exists() or target.is_symlink():
        verify_export(target, payloads)
        return "verified"
    with tempfile.TemporaryDirectory(dir=root / "work") as tmp:
        staged = Path(tmp) / "corpus"
        for name, data in payloads.items():
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        verify_export(staged, payloads)
        require(not target.exists() and not target.is_symlink(), "destination appeared")
        staged.rename(target)
    return "published"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true", help="verify the existing export only")
    args = cli.parse_args()
    try:
        print(export(tinyasr.ROOT, args.check))
    except (ValueError, OSError, KeyError, TypeError) as error:
        sys.exit(f"Corpus validation failed: {error}")
