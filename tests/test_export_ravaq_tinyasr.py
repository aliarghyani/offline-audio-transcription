"""Synthetic export contract checks. No recordings or ASR engines are used."""

import hashlib
import json
from pathlib import Path

import pytest


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import export_ravaq_tinyasr as exp

    monkeypatch.setattr(exp, "COUNT", 2)
    pinned = {"build": {"exe": exp.FIXED_EXE}, "engine": "TinyASR"}
    monkeypatch.setattr(exp.tinyasr, "provenance", lambda: pinned)
    root = tmp_path
    local = root / "work/tinyasr-local-v2"
    local.mkdir(parents=True)
    monkeypatch.setattr(exp.tinyasr, "LOCAL", local)
    for name in ("runner.exe", "build.json", *exp.tinyasr.WEIGHTS):
        (local / name).touch()
    (root / "exports").mkdir()
    (root / "sessions/ravaq").mkdir(parents=True)
    runs = root / "work/tinyasr-runs"
    runs.mkdir(parents=True)
    ids = []
    for n in (1, 2):
        source = root / f"sessions/ravaq/Ravaq-{n:02}.m4a"
        source.write_bytes(bytes([n]))
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        prefix = digest[:16] + "-"
        if n == 1:
            monkeypatch.setattr(exp, "DEFECT", prefix + "old")
            monkeypatch.setattr(exp, "CORRECTED", (prefix + "a", prefix + "b"))
            ids = [exp.DEFECT, *exp.CORRECTED]
        else:
            ids.append(prefix + "single")
        for run_id in ids if n == 1 else ids[-1:]:
            run = runs / run_id
            run.mkdir()
            word = {"start": 0.1, "end": 0.5, "join": False, "text": "می\u200cروم،"}
            data = {
                "format": "tinyasr-experiment-v1",
                "engine_api": 10,
                "source": source.name,
                "source_sha256": digest,
                "config": exp.CONFIG,
                "provenance": pinned,
                "warnings": [],
                "text": word["text"],
                "native_segments": [{"words": [word]}],
                "metrics": {
                    "audio_s": 1,
                    "model_load_s": 0.1,
                    "preparation_s": 0.2,
                    "inference_s": 0.5,
                    "wall_before_json_s": 1,
                    "rtf": 0.5,
                    "throughput": 2,
                    "word_span_s": 0.4,
                    "segments": 1,
                    "words": 1,
                    "timed_words": 1,
                    "peak_working_set_bytes": dict.fromkeys(exp.PEAKS, 10),
                },
            }
            if run_id == exp.DEFECT:
                data["provenance"] = {**pinned, "build": exp.OLD_BUILD}
                metrics = data["metrics"]
                metrics["wall_s"] = metrics.pop("wall_before_json_s")
                metrics["wall_throughput"] = 1
                del metrics["peak_working_set_bytes"]["python_process_to_date"]
                metrics["peak_working_set_bytes"]["python"] = 10
            (run / "transcript.txt").write_bytes(data["text"].encode())
            (run / "transcript.json").write_bytes(json.dumps(data, ensure_ascii=False).encode())
    return exp, root, runs / ids[-1]


def test_export_and_idempotence(corpus):
    exp, root, _ = corpus
    assert exp.export(root) == "published"
    out = root / "exports/ravaq-tinyasr"
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    manifest = json.loads(before[out / "manifest.json"])
    assert manifest["statistics"]["words"] == 2
    assert manifest["statistics"]["totals_seconds"]["audio_s"] == "2"
    assert manifest["inventory"]["candidate_runs"] == 4
    assert manifest["episodes"][0]["selected_run"] == min(exp.CORRECTED)
    assert manifest["acoustic_verification"] == "unverified"
    for episode in manifest["episodes"]:
        run = root / "work/tinyasr-runs" / episode["selected_run"]
        for ext, file in episode["transcripts"].items():
            data = before[out / file["path"]]
            assert data == (run / f"transcript.{ext}").read_bytes()
            assert hashlib.sha256(data).hexdigest() == file["sha256"]
    assert before[out / "Ravaq-01/transcript.fa.txt"].decode() == "می\u200cروم،"
    assert exp.export(root) == exp.export(root, check=True) == "verified"
    assert all(p.read_bytes() == data for p, data in before.items())


@pytest.mark.parametrize(
    "failure",
    [
        "missing_txt",
        "missing_json",
        "invalid_utf8",
        "invalid_json",
        "nonfinite",
        "wrong_type",
        "unknown_metric",
        "source",
        "text",
        "negative",
        "overlap",
        "bounds",
        "counts",
        "provenance",
        "warning",
        "duplicate",
    ],
)
def test_bad_input_never_publishes(corpus, failure):
    exp, root, run = corpus
    path = run / "transcript.json"
    txt = run / "transcript.txt"
    data = json.loads(path.read_bytes())
    word = data["native_segments"][0]["words"][0]
    if failure == "missing_txt":
        txt.unlink()
    elif failure == "missing_json":
        path.unlink()
    elif failure == "invalid_utf8":
        txt.write_bytes(b"\xff")
    elif failure == "invalid_json":
        path.write_bytes(b"{")
    elif failure == "nonfinite":
        data["metrics"]["audio_s"] = float("nan")
    elif failure == "wrong_type":
        data["config"]["tinypar"] = 0
    elif failure == "unknown_metric":
        data["metrics"]["extra"] = 123
    elif failure == "source":
        (root / "sessions/ravaq/Ravaq-02.m4a").write_bytes(b"changed")
    elif failure == "text":
        txt.write_bytes(b"different")
    elif failure == "negative":
        word["start"] = -0.1
    elif failure == "overlap":
        data["native_segments"][0]["words"].append(word)
    elif failure == "bounds":
        word["end"] = 1.1
    elif failure == "counts":
        data["metrics"]["timed_words"] = 0
    elif failure == "provenance":
        data["provenance"]["build"]["exe"] = "changed"
    elif failure == "warning":
        data["warnings"] = ["unexpected warning"]
    elif failure == "duplicate":
        import shutil

        shutil.copytree(run, run.with_name(run.name + "-duplicate"))
    if failure not in {"missing_json", "invalid_json"}:
        path.write_bytes(json.dumps(data).encode())
    with pytest.raises(ValueError):
        exp.export(root)
    assert not (root / "exports/ravaq-tinyasr").exists()


def test_corrected_conflict(corpus):
    exp, root, _ = corpus
    run = root / "work/tinyasr-runs" / exp.CORRECTED[1]
    path = run / "transcript.json"
    data = json.loads(path.read_bytes())
    data["text"] = data["native_segments"][0]["words"][0]["text"] = "متفاوت"
    path.write_bytes(json.dumps(data).encode())
    (run / "transcript.txt").write_bytes(data["text"].encode())
    with pytest.raises(ValueError, match="conflicting corrected runs"):
        exp.export(root)


def test_existing_export_protected(corpus):
    exp, root, _ = corpus
    exp.export(root)
    file = root / "exports/ravaq-tinyasr/Ravaq-02/transcript.fa.txt"
    file.write_bytes(b"protected")
    for check in (True, False):
        with pytest.raises(ValueError, match="conflicting export"):
            exp.export(root, check)
        assert file.read_bytes() == b"protected"


def test_failed_staging_not_published(corpus, monkeypatch):
    exp, root, _ = corpus

    def fail(*args):
        raise ValueError("staged mismatch")

    monkeypatch.setattr(exp, "verify_export", fail)
    with pytest.raises(ValueError, match="staged mismatch"):
        exp.export(root)
    assert not (root / "exports/ravaq-tinyasr").exists()


def test_warning_classification(corpus):
    exp, _, _ = corpus
    warning = "[mov,mp4,m4a,3gp,3g2,mj2 @ 0abc] stream 0, timescale not set\n"
    assert exp.classify([warning + "    Last message repeated 8 times\n"], ".m4a") == [
        {"category": "m4a_missing_timescale", "occurrences": 9}
    ]
    with pytest.raises(ValueError, match="unclassified"):
        exp.classify([warning + "unexpected\n"], ".m4a")


def test_non_corpus_runs_are_not_read(corpus):
    exp, root, _ = corpus
    unrelated = root / "work/tinyasr-runs" / (exp.SMOKE_PREFIX + "unrelated")
    unrelated.mkdir()
    (unrelated / "transcript.json").write_bytes(b"not JSON")
    assert exp.export(root) == "published"


def test_redirected_parent_rejected(corpus, monkeypatch):
    exp, root, _ = corpus
    original = Path.resolve

    def redirect(path, *args, **kwargs):
        if path == root / "exports":
            return root / "other"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirect)
    with pytest.raises(ValueError, match="redirected path"):
        exp.export(root)
