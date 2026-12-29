"""Experimental bridge contract tests. No network, production artifacts, or model required."""

import hashlib
import importlib.util
import json
import socket
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[1] / "scripts/tinyasr.py"
spec = importlib.util.spec_from_file_location("tinyasr_experiment", script)
tinyasr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tinyasr)

FOOTER = "END\t10\t0.1\t0.2\n"
WORDS = "0\t0.04\tfalse\tمی\u200cروم،\n\n0.08\t0.12\tfalse\tخانه\n0.12\t0.16\ttrue\t!\n\n"


def test_native_pieces_and_persian():
    segments, times = tinyasr.parse((WORDS + FOOTER).encode(), 0.2)
    assert [len(s["words"]) for s in segments] == [1, 2]
    assert tinyasr.render(segments) == "می\u200cروم، خانه!"
    assert times == {"model_load_s": 0.1, "inference_s": 0.2}
    assert tinyasr.parse(FOOTER.encode(), 1)[0] == []


@pytest.mark.parametrize("record", [
    "nan\t0.1\tfalse\tword\n\n", "-1\t0.1\tfalse\tword\n\n",
    "0.2\t0.1\tfalse\tword\n\n", "0\t0.25\tfalse\tword\n\n",
    "0\t0.1\tfalse\tword\n\n0.09\t0.2\tfalse\tword\n\n",
    "0\t0.1\tmissing\tword\n\n", "0\t0.1\ttrue\tword\n", "\n",
])
def test_bad_native_output(record):
    with pytest.raises(ValueError):
        tinyasr.parse((record + FOOTER).encode(), 0.2)


def test_invalid_footer_or_encoding():
    for data in (WORDS.encode(), b"\xff", b"END\t9\t1\t2\n", b"END\t10\t1\tNaN\n"):
        with pytest.raises(ValueError):
            tinyasr.parse(data, 1)


def test_padded_frame_boundary():
    segments, _ = tinyasr.parse(("0.2\t0.28\tfalse\tword\n\n" + FOOTER).encode(), 0.24)
    assert segments[0]["words"][0]["end"] == 0.28


def test_reject_unc_before_open(monkeypatch):
    def fail(*args):
        pytest.fail("unexpected file access")

    monkeypatch.setattr(Path, "is_file", fail)
    with pytest.raises(ValueError, match="local drive"):
        tinyasr.transcribe(Path(r"\\server\share\input.wav"), 1)


def test_failed_setup_can_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(tinyasr, "WORK", tmp_path)
    monkeypatch.setattr(tinyasr, "LOCAL", tmp_path / "new")
    for _ in range(2):
        with pytest.raises(FileNotFoundError):
            tinyasr.setup()
        assert not tinyasr.LOCAL.exists()


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    def offline(*args):
        pytest.fail("unexpected network call")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "create_connection", offline)
    monkeypatch.setattr(tinyasr, "LOCAL", tmp_path)
    monkeypatch.setattr(tinyasr, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(tinyasr, "peak_bytes", lambda handle: 10)
    exe = tmp_path / "runner.exe"
    exe.write_bytes(b"fixture")
    digest = hashlib.sha256(b"fixture").hexdigest()
    (tmp_path / "build.json").write_text(json.dumps({
        "revision": tinyasr.REVISION, "rustc": tinyasr.RUST,
        "bridge": tinyasr.sha256_file(tinyasr.BRIDGE), "exe": digest,
    }))
    for name in tinyasr.WEIGHTS:
        (tmp_path / name).write_bytes(b"fixture")
    monkeypatch.setattr(tinyasr, "WEIGHTS", {name: ("packed", digest) for name in tinyasr.WEIGHTS})

    def execute(command):
        if command[0] == "ffmpeg":
            assert command[command.index("-protocol_whitelist") + 1] == "file"
            Path(command[-1]).write_bytes(b"\0" * 12800)
            return b"", 12, ""
        assert command[0] == exe
        return (WORDS + FOOTER).encode(), 20, ""

    monkeypatch.setattr(tinyasr, "execute", execute)
    return tmp_path


def test_provenance_and_immutable_runs(isolated, tiny_wav):
    first = tinyasr.transcribe(tiny_wav, 8)
    saved = (first / "transcript.json").read_bytes()
    doc = json.loads(saved)
    assert doc["source_sha256"] == hashlib.sha256(tiny_wav.read_bytes()).hexdigest()
    assert doc["provenance"]["model_revision"] == tinyasr.MODEL_REVISION
    assert doc["provenance"]["files"]["fa.tzf"]["bytes"] == 7
    assert doc["text"].encode() == (first / "transcript.txt").read_bytes()
    assert doc["metrics"]["timed_words"] == 3
    assert tinyasr.transcribe(tiny_wav, 8) != first
    assert (first / "transcript.json").read_bytes() == saved


@pytest.mark.parametrize("name", ["runner.exe", "fa.tzf", "silero_vad.onnx"])
def test_modified_payload(isolated, tiny_wav, name):
    (isolated / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        tinyasr.transcribe(tiny_wav, 8)
    assert not tinyasr.RUNS.exists()


def test_batch_continues_after_failure(isolated, tiny_wav, monkeypatch, capsys):
    bad = isolated / "a.mp3"
    bad.touch()
    execute = tinyasr.execute

    def fail_one(command):
        if bad in command:
            raise RuntimeError("decoder failed")
        return execute(command)

    monkeypatch.setattr(tinyasr, "execute", fail_one)
    assert tinyasr.main([str(isolated)]) == 1
    assert "a.mp3: decoder failed" in capsys.readouterr().err
    assert len(list(tinyasr.RUNS.glob("*/transcript.json"))) == 1
    assert bad.read_bytes() == b""
