"""Read-only adapters for the independent transcript QA script."""

import hashlib
from pathlib import Path

from export_ravaq_tinyasr import number, require, validate_native
from tinyasr import render

from session_pipeline.artifacts import validate_artifact
from session_pipeline.asr_quality import load_canonical
from session_pipeline.models import session_id_from_sha256, sha256_file
from session_pipeline.transcript_qa import decode, digest


def local(path):
    path = Path(path).absolute()
    require(not path.drive.startswith("\\\\") and path.resolve() == path, "redirected path")
    return path


def tiny(doc):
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
        "native schema",
    )
    require(type(doc["engine_api"]) is int and doc["engine_api"] == 10, "engine API")
    require(
        doc["provenance"]["engine"] == "TinyASR" and doc["config"]["language"] == "fa",
        "engine metadata",
    )
    config = doc["config"]
    require(
        all(type(config[k]) is int and config[k] > 0 for k in ("rate", "beam", "threads"))
        and type(config["tinypar"]) is bool
        and config["pcm"] == "mono f32le"
        and config["vad"] == "silero",
        "invalid native configuration",
    )
    require(
        isinstance(doc["source"], str)
        and Path(doc["source"]).name == doc["source"]
        and doc["source"].strip(),
        "invalid native source",
    )
    provenance = doc["provenance"]
    for key in ("bridge", "exe"):
        session_id_from_sha256(provenance["build"][key])
    require(
        all(
            isinstance(provenance[k], str) and provenance[k].strip()
            for k in ("model_revision", "model_repo")
        )
        and all(
            isinstance(provenance["build"][k], str) and provenance["build"][k].strip()
            for k in ("revision", "bridge", "exe", "rustc")
        )
        and isinstance(provenance["files"], dict)
        and provenance["files"],
        "native provenance",
    )
    for model in provenance["files"].values():
        session_id_from_sha256(model["sha256"])
        session_id_from_sha256(model["gzip_sha256"])
        require(type(model["bytes"]) is int and model["bytes"] > 0, "native model size")
    metrics = doc["metrics"]
    peaks = metrics["peak_working_set_bytes"]
    require(
        metrics.keys()
        == {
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
            "wall_before_json_s",
        }
        and number(metrics["wall_before_json_s"])
        and metrics["wall_before_json_s"]
        >= sum(metrics[k] for k in ("model_load_s", "inference_s", "preparation_s"))
        and isinstance(peaks, dict)
        and peaks.keys() == {"ffmpeg", "tinyasr", "python_process_to_date"}
        and all(type(n) is int and n > 0 for n in peaks.values()),
        "invalid runtime metrics",
    )
    require(
        isinstance(doc["warnings"], list) and all(isinstance(w, str) for w in doc["warnings"]),
        "invalid warnings",
    )
    validate_native(doc)
    segments = []
    for index, segment in enumerate(doc["native_segments"], 1):
        words = segment["words"]
        prefix = " " if index > 1 and not words[0]["join"] else ""
        segments.append(
            dict(
                id=index,
                prefix=prefix,
                text=render([segment]),
                start=words[0]["start"],
                end=words[-1]["end"],
            )
        )
    return segments, doc["metrics"]["audio_s"], doc["text"]


def whisper(path, doc):
    validate_artifact(doc)
    require(
        type(doc["schema_version"]) is int
        and doc["status"] in {"SUCCEEDED", "SUCCEEDED_WITH_WARNINGS"},
        "unsupported ASR status",
    )
    require(
        doc["session_id"] == session_id_from_sha256(doc["source_sha256"])
        and doc["source"]["sha256"] == doc["source_sha256"],
        "source binding",
    )
    if doc["artifact_type"] == "asr":
        require(doc["status"] == "SUCCEEDED", "canonical ASR requires success")
        require(load_canonical(path, doc["session_id"]) == doc, "canonical input changed")
        require(doc["human_verified"] is False, "unexpected verification claim")
    else:
        require(
            doc["reviewed_text_authoritative"] is True
            and doc["qa"]["coverage_validation_pass"] is True,
            "alignment coverage",
        )
    require(
        doc["cloud_llm_required"] is False
        and isinstance(doc["configuration"], dict)
        and isinstance(doc["model"], dict)
        and doc["model"],
        "invalid metadata",
    )
    session_id_from_sha256(doc["stage_fingerprint"])
    duration = doc["probe"]["duration_seconds"]
    require(number(duration) and duration > 0, "invalid duration")
    require(
        type(doc["segment_count"]) is int and len(doc["segments"]) == doc["segment_count"] > 0,
        "segment count",
    )
    result = []
    previous = 0
    unaligned = 0
    for index, segment in enumerate(doc["segments"], 1):
        start, end = segment["start"], segment["end"]
        require(
            number(start) and number(end) and previous <= start <= end <= duration, "segment order"
        )
        previous = start
        if doc["artifact_type"] == "aligned_asr":
            require(
                type(segment["reviewed_segment_index"]) is int
                and segment["reviewed_segment_index"] == index - 1,
                "alignment order",
            )
        last = 0
        words = segment.get("words", [])
        require(isinstance(words, list), "invalid words")
        for word in words:
            require(isinstance(word, dict), "invalid word metadata")
            a, b = word.get("start"), word.get("end")
            require(isinstance(word["word"], str), "word metadata")
            if doc["artifact_type"] == "aligned_asr":
                require(
                    word["status"] == ("UNALIGNED_WORD" if a is None else "ALIGNED"),
                    "word alignment status",
                )
            if a is None and b is None:
                require(word.get("status") in (None, "UNALIGNED_WORD"), "word status")
                unaligned += 1
                continue
            require(number(a) and number(b) and last <= a <= b <= duration, "word time")
            last = a
        result.append(
            dict(
                id=segment.get("reviewed_segment_id", segment.get("id", index)),
                prefix="" if index == 1 else "\n",
                text=segment["text"],
                start=start,
                end=end,
                speaker=segment.get("speaker"),
            )
        )
    if doc["artifact_type"] == "aligned_asr":
        require(
            type(doc["qa"]["unaligned_word_count"]) is int
            and doc["qa"]["unaligned_word_count"] == unaligned,
            "unaligned word count",
        )
    return result, duration, "\n".join(s["text"] for s in result) + "\n"


def manifest_binding(path, raw, doc, txt_sha, raw_sha):
    data = path.read_bytes()
    manifest = decode(data)
    require(
        manifest["schema_version"] == 1
        and manifest["format"] == doc["format"]
        and manifest["engine_api"] == doc["engine_api"]
        and manifest["structural_validation"] == "passed",
        "manifest contract",
    )
    entries = [
        e
        for e in manifest["episodes"]
        if e["transcripts"]["json"]["path"] == raw.relative_to(path.parent).as_posix()
    ]
    require(len(entries) == 1, "missing or ambiguous manifest entry")
    entry = entries[0]
    require(
        entry["source_sha256"] == doc["source_sha256"]
        and Path(entry["source"]).name == doc["source"]
        and entry["transcripts"]["json"]["sha256"] == raw_sha
        and entry["transcripts"]["txt"]["sha256"] == txt_sha
        and entry["transcripts"]["txt"]["path"]
        == raw.with_suffix(".txt").relative_to(path.parent).as_posix()
        and entry["structural_validation"] == "passed"
        and entry["metrics"] == doc["metrics"]
        and manifest["config"] == doc["config"]
        and manifest["provenance"] == doc["provenance"],
        "manifest mismatch",
    )
    return entry["episode"], hashlib.sha256(data).hexdigest()


def read(path, *, source_id=None, audio=None, manifest=None, expected=None, mixed=False):
    path = local(path)
    data = path.read_bytes()
    raw_sha = hashlib.sha256(data).hexdigest()
    require(expected is None or expected == raw_sha, "raw checksum mismatch")
    meta = dict(
        raw_sha256=raw_sha,
        raw_json_sha256=None,
        source_sha256=None,
        engine=None,
        duration_s=None,
        manifest_sha256=None,
        audio="unavailable",
        txt_sha256=None,
        suffix="",
    )
    if path.suffix == ".txt":
        require(
            (not manifest or mixed) and not audio, "plain text has no authenticated audio binding"
        )
        text = data.decode("utf-8")
        segments = [
            dict(id=i, text=line, prefix="")
            for i, line in enumerate(text.splitlines(keepends=True), 1)
        ]
        meta.update(format="utf8-text", txt_sha256=raw_sha)
    elif path.suffix == ".json":
        doc = decode(data)
        fmt = doc.get("format", doc.get("artifact_type"))
        require(fmt in {"tinyasr-experiment-v1", "asr", "aligned_asr"}, "unsupported JSON")
        sha = doc["source_sha256"]
        session_id_from_sha256(sha)
        if fmt == "tinyasr-experiment-v1":
            segments, duration, text = tiny(doc)
            engine = {k: doc[k] for k in ("engine_api", "config", "provenance")}
        else:
            segments, duration, text = whisper(path, doc)
            engine = {k: doc[k] for k in ("model", "configuration", "stage_fingerprint")}
        txt = local(path.with_suffix(".txt")).read_bytes()
        txt_sha = hashlib.sha256(txt).hexdigest()
        require(
            txt.decode("utf-8") == text and doc.get("rendered_txt_sha256", txt_sha) == txt_sha,
            "TXT/JSON mismatch",
        )
        if manifest and (not mixed or fmt == "tinyasr-experiment-v1"):
            require(fmt == "tinyasr-experiment-v1", "unsupported manifest")
            name, checksum = manifest_binding(local(manifest), path, doc, txt_sha, raw_sha)
            require(source_id in (None, name), "manifest identity mismatch")
            source_id = name
            meta["manifest_sha256"] = checksum
        if audio:
            require(sha256_file(local(audio)) == sha, "audio checksum mismatch")
            meta["audio"] = "hash_verified"
        meta.update(
            format=fmt,
            source_sha256=sha,
            raw_json_sha256=raw_sha,
            txt_sha256=txt_sha,
            engine=engine,
            duration_s=duration,
            suffix="\n" if fmt in {"asr", "aligned_asr"} else "",
        )
    else:
        raise ValueError("unsupported format")
    require(text.strip() and all(isinstance(s["text"], str) for s in segments), "empty text")
    require(
        "".join(s["prefix"] + s["text"] for s in segments) + meta["suffix"] == text,
        "reconstruction mismatch",
    )
    for s in segments:
        s.setdefault("speaker", None)
        s.setdefault("start", None)
        s.setdefault("end", None)
    require(
        all(
            type(s["id"]) in (int, str) and (s["speaker"] is None or isinstance(s["speaker"], str))
            for s in segments
        )
        and len({s["id"] for s in segments}) == len(segments),
        "invalid segment metadata",
    )
    meta.update(
        source_id=source_id or meta["source_sha256"] or digest(str(path)),
        source_version=meta["source_sha256"] or raw_sha,
        text_sha256=hashlib.sha256(text.encode()).hexdigest(),
    )
    return meta, segments
