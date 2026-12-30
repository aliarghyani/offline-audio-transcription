"""Reproduce the authorized pilot. Historical evidence is pinned, never inferred."""

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import transcript_qa as cli

from session_pipeline.artifacts import read_artifact
from session_pipeline.models import sha256_file
from session_pipeline.transcript_qa import anchor, check, decode, digest, review

PILOT = "4b122f0b5c4a1d0614292f43fa76146fe4d2f4dbbc76de3cd00ab31ef8899790"
CONTROL = "f8304f2395fbe842181e6eaccb755ca8a6573df435b18d951dc5d894f820244d"
SAMPLE = [1, 2, 3, 23, 24, 25, 88, 89, 90, 178, 179, 180]
ROOT = cli.ROOT
CORPUS = ROOT / "exports/ravaq-tinyasr"
MANIFEST = CORPUS / "manifest.json"
GLOSSARY = cli.CONFIG / "ravaq.json"


def trusted(path, expected):
    data = cli.local(path).read_bytes()
    check(hashlib.sha256(data).hexdigest() == expected, "unrecognized evidence")
    return data


def trusted_reports(path, meta):
    """Authorize only the confirmed records in the pinned source, outside the ledger."""
    data = decode(trusted(path, PILOT))
    check(meta["manifest_sha256"] == data["manifest_sha256"], "manifest changed")
    return [
        digest([PILOT, row])
        for row in data["issues"]
        if row["episode"] == meta["source_id"]
        and row["decision"] == "accepted_human_audio_review"
        and row["source_sha256"] == meta["source_sha256"]
        and row["raw_json_sha256"] == meta["raw_json_sha256"]
    ]


def locate(run, n, raw, position=None):
    text = run.segments[n - 1]["text"]
    matches = [m.start() for m in re.finditer("(?=" + re.escape(raw) + ")", text)] if raw else []
    check(not raw or matches, "missing span")
    a = matches[position] if position is not None else matches[0] if len(matches) == 1 else None
    b = a + len(raw) if a is not None else None
    units = [
        uid
        for uid, parts in run.units.items()
        for part in parts
        if part["segment"] == n
        and (part["start"] <= a < b <= part["end"] if a is not None else part["start"] == 0)
    ]
    check(len(units) == 1, "span outside selection")
    return units[0], matches, a, b


def record(run, row, origin, position=None):
    n, raw = row["segment_index_1based"], row["raw"]
    uid, matches, a, b = locate(run, n, raw, position)
    segment = run.segments[n - 1]
    evidence = dict(type="pilot", origin=origin, record=row, offsets=matches)
    flag = None
    if a is None:
        flag = anchor(
            row.get("segment_start_s", segment["start"]), row.get("segment_end_s", segment["end"])
        )
    category = row["category"]
    previous = row.get("previous_decision", row["decision"])
    p = dict(
        segment=n,
        start=a,
        end=b,
        raw=raw if a is not None else None,
        proposed=row["proposed"] if a is not None else None,
        category=category,
        impact="high" if previous == "listen_required" else "medium",
        explanation=row.get("note", "Bound historical candidate"),
        uncertainty=row.get("textual_confidence", "approximate human report"),
        recommended=previous,
    )
    issue = run.issue(uid, p, evidence, flag=flag)
    issue["decision"] = previous
    if raw and a is None:
        issue["decision"] = "unresolved"
    return issue


def replay(ledger, payload):
    check(hashlib.sha256(payload).hexdigest() == PILOT, "unrecognized pilot evidence")
    data = decode(payload)
    run = ledger.run
    check(run.meta["manifest_sha256"] == data["manifest_sha256"], "manifest changed")
    rows = [r for r in data["issues"] if r["episode"] == run.meta["source_id"]]
    issues, reports = [], []
    for row in rows:
        n = row["segment_index_1based"]
        check(
            row["raw_json_sha256"] == run.meta["raw_sha256"]
            and row["source_sha256"] == run.meta["source_sha256"],
            "stale pilot source",
        )
        segment = run.segments[n - 1]
        check(
            segment["start"] == row["segment_start_s"]
            and row["segment_end_s"] == (segment["end"] if row["raw"] else run.meta["duration_s"]),
            "pilot anchor mismatch",
        )
        issue = record(run, row, PILOT)
        issues.append(issue)
        if row["decision"] == "accepted_human_audio_review":
            check(
                issue["span"]
                and row["accepted_replacement"] == row["proposed"]
                and row["acoustic_verification"] == "human_reported_confirmed",
                "human report mismatch",
            )
            reports.append((issue["issue_id"], row))
    ledger.append("evidence", issues=issues)
    for key, row in reports:
        if ledger.has_decision(key):
            continue
        human = row["human_review"]
        event = review(
            ledger.issues[key],
            row["decision"],
            human["reviewer"],
            row["id"] + " / " + PILOT,
            run,
            human,
        )
        ledger.append("decision", **event)
    return len(rows)


def controlled(ledger):
    run = ledger.run
    check(
        run.meta["source_sha256"]
        == "2b1dd3521a99c4ba1b84ebf12befa1161b3656fd25260d61b6b05e8df01a8af3",
        "controlled source mismatch",
    )
    issues = []
    for n, raw, proposed, category, decision, position, note in [
        (23, "ناف برد چیه", "ناف‌بر چیه", "word_boundary", "context_candidate", None, "05:27–05:51"),
        (24, "تو همون فامیل", "توی همون خانواده", "semantic", "unresolved", None, "05:27–05:51"),
        (25, "سلب می‌کرده", "صلب میکرده", "spelling", "context_candidate", None, "05:27–05:51"),
        (88, "موزیانه", "موذیانه", "orthography", "context_candidate", 0, "21:51–22:06"),
        (88, "موزیانه", "موذیانه", "orthography", "context_candidate", 1, "21:51–22:06"),
        (
            89,
            "که دال بر اجتناب از مسئولیت اونو",
            "که دال بر اجتناب از مسئولیته، اون رو",
            "punctuation",
            "context_candidate",
            None,
            "21:51–22:06",
        ),
    ]:
        row = dict(
            segment_index_1based=n,
            raw=raw,
            proposed=proposed,
            category=category,
            decision=decision,
            note=note,
        )
        issues.append(record(run, row, CONTROL, position))
    ledger.append("evidence", issues=issues)
    if ledger.has_decision(issues[2]["issue_id"]):
        return
    ledger.decide(
        issues[2]["issue_id"],
        "rejected",
        "controlled-validation",
        "Retain سلب per supplied finding / " + CONTROL,
    )


def settings(path, name, glossary=None, selected=None, audio=None, manifest=None):
    return dict(
        path=str(path),
        source_id=name,
        selected=selected,
        expected=None,
        policy=str(cli.CONFIG / "policy.json"),
        glossary=str(glossary) if glossary else None,
        manifest=str(manifest) if manifest else None,
        audio=str(audio) if audio else None,
        provider=None,
    )


def execute(options, evidence=None):
    start = time.perf_counter()
    first = cli.prepare(options)
    elapsed = time.perf_counter() - start
    run = cli.reopen(first["run"])
    ledger = run.ledger()
    initial = Counter(i["category"] for uid in run.units for i in run.read_unit(uid))
    if evidence:
        evidence(ledger)
    result = cli.render(ledger)
    folder = Path(result["output"])
    files = [folder / "reviewed.json", folder / "reviewed.txt"]
    before = [sha256_file(p) for p in files]
    start = time.perf_counter()
    resumed = cli.prepare(options)["reused"]
    resume_seconds = time.perf_counter() - start
    check(resumed == len(run.units), "resume failure")
    replayed = cli.render(cli.reopen(run.fingerprint).ledger())
    check(replayed["head"] == result["head"], "ledger changed")
    check(before == [sha256_file(p) for p in files], "rerender failure")
    document = read_artifact(files[0])
    check(document["reviewed_txt_sha256"] == before[1], "reviewed pair mismatch")
    raw = Path(options["path"])
    text = (raw.with_suffix(".txt")).read_bytes().decode("utf-8")
    expected = text
    edits = []
    for key in document["applied"]:
        issue = ledger.issues[key]
        index = issue["segment_index_1based"] - 1
        offset = sum(len(s["prefix"] + s["text"]) for s in run.segments[:index])
        offset += len(run.segments[index]["prefix"])
        span = issue["span"]
        a, b = offset + span["start_char"], offset + span["end_char"]
        check(text[a:b] == span["raw"], "raw diff binding")
        edits.append((a, b, issue["accepted_replacement"]))
    for a, b, replacement in sorted(edits, reverse=True):
        expected = expected[:a] + replacement + expected[b:]
    check(files[1].read_bytes() == expected.encode(), "unexpected reviewed diff")
    result.update(
        seconds=round(elapsed, 4),
        reused=first["reused"],
        resumed=resumed,
        resume_seconds=round(resume_seconds, 4),
        source=options["source_id"],
        checked_units=len(run.units),
        requires_listening=sum(i["decision"] == "listen_required" for i in ledger.queue()),
        reviewed_sha256=before[1],
        raw_chars=len(text),
        segment_chars=sum(len(s["text"]) for s in run.segments),
        local_categories=initial,
    )
    return result


def attachment(folder, name):
    path = folder / name
    supplied = path.with_stem(path.stem + " (1)")
    return supplied if supplied.exists() else path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attachments", type=Path)
    folder = parser.parse_args().attachments
    pilot_path = attachment(folder, "Ravaq_Transcript_QA_Pilot_v0.2.json")
    pilot = trusted(pilot_path, PILOT)
    trusted(attachment(folder, "Ravaq_Controlled_QA_Validation_v0.1.md"), CONTROL)
    manifest = decode(trusted(MANIFEST, decode(pilot)["manifest_sha256"]))
    results, raw_files = [], [MANIFEST]
    options = []
    for name in ("Ravaq-01", "Ravaq-19", "Ravaq-38"):
        path = CORPUS / name / "transcript.fa.json"
        audio = ROOT / "sessions/ravaq" / (name + ".m4a")
        entry = next(e for e in manifest["episodes"] if e["episode"] == name)
        native = ROOT / "work/tinyasr-runs" / entry["selected_run"] / "transcript.json"
        raw_files.extend(
            [path, path.with_suffix(".txt"), audio, native, native.with_suffix(".txt")]
        )
        for ext in (".json", ".txt"):
            check(
                sha256_file(path.with_suffix(ext)) == sha256_file(native.with_suffix(ext)),
                "native export mismatch",
            )
        selection = SAMPLE if name == "Ravaq-19" else None
        options.append(settings(path, name, GLOSSARY, selection, audio, MANIFEST))
    for fmt, path in [
        ("whisper-raw", ROOT / "outputs/s-f2de46b97c3c66db70eb/transcript.raw.fa.json"),
        ("whisper-aligned", ROOT / "exports/ravaq/ravaq-01/transcript.fa.json"),
    ]:
        options.append(settings(path, fmt, audio=ROOT / "sessions/ravaq/Ravaq-01.m4a"))
        raw_files.extend([path, path.with_suffix(".txt")])
    sample = ROOT / "tests/fixtures/qa-software.txt"
    raw_files.append(sample)
    options.append(settings(sample, "software", cli.CONFIG / "software.json"))
    before = [sha256_file(p) for p in raw_files]
    for opt in options:
        name = opt["source_id"]
        if name in {"Ravaq-01", "Ravaq-38"}:
            opt["pilot"] = str(cli.local(pilot_path))
        evidence = (
            controlled
            if name == "Ravaq-19"
            else (lambda ledger: replay(ledger, pilot))
            if name in {"Ravaq-01", "Ravaq-38"}
            else None
        )
        results.append(execute(opt, evidence))
    check(before == [sha256_file(p) for p in raw_files], "source changed")
    check(sum(r["applied"] for r in results) == 3, "unexpected pilot decision count")
    check(sum(r["decisions"]["rejected"] for r in results) == 1, "unexpected rejected count")
    print(
        json.dumps(
            dict(
                sources=results,
                unchanged=len(raw_files),
                categories=Counter(c for r in results for c in r["categories"].elements()),
                local_categories=Counter(
                    c for r in results for c in r["local_categories"].elements()
                ),
                totals=Counter(d for result in results for d in result["decisions"].elements()),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
