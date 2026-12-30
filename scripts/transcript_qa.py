"""Local-only CLI. All writes are confined to ignored work/transcript-qa."""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import qa_inputs

from session_pipeline.artifacts import atomic_write_json, read_artifact, seal_artifact
from session_pipeline.models import sha256_file
from session_pipeline.review_merge import write_text_atomic
from session_pipeline.transcript_qa import Run, check, decode, publish

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "work/transcript-qa"
CONFIG = ROOT / "config/transcript-qa"
PROMPT = ROOT / "docs/TRANSCRIPT-QA-AGENT.md"
ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RecursionError)


local = qa_inputs.local


def load(settings):
    files = {
        k: local(v)
        for k, v in settings.items()
        if k in {"path", "manifest", "audio", "glossary", "policy", "provider"} and v
    }
    check(
        all(not p.is_relative_to(local(WORK)) for p in files.values()),
        "QA outputs cannot be inputs",
    )
    meta, segments = qa_inputs.read(
        files["path"],
        manifest=files.get("manifest"),
        audio=files.get("audio"),
        source_id=settings["source_id"],
        expected=settings["expected"],
        mixed=settings.get("mixed", False),
    )
    meta["prompt_sha256"] = sha256_file(PROMPT)
    meta["contract_sha256"] = {
        p.resolve().relative_to(ROOT).as_posix(): sha256_file(p)
        for p in (
            Path(__file__),
            Path(qa_inputs.__file__),
            ROOT / "src/session_pipeline/transcript_qa.py",
        )
    }
    configs = {
        k: decode(files[k].read_bytes()) for k in ("policy", "glossary", "provider") if k in files
    }
    if settings.get("pilot"):
        from qa_pilot import trusted_reports

        configs["trusted_reports"] = trusted_reports(local(settings["pilot"]), meta)
    return Run(local(WORK), meta, segments, selected=settings["selected"], **configs)


def prepare(settings, inspect=False):
    run = load(settings)
    if inspect:
        return dict(run=run.fingerprint, source=run.meta, units=len(run.units))
    descriptor = run.folder / "run.json"
    if descriptor.exists():
        existing = read_artifact(descriptor)["settings"]
        check(load(existing).fingerprint == run.fingerprint, "conflicting run settings")
    else:
        publish(descriptor, dict(settings=settings))
    reused = run.prepare()
    return dict(status(run.ledger()), reused=reused)


def reopen(key):
    check(re.fullmatch(r"[a-f0-9]{64}", key), "invalid run ID")
    settings = read_artifact(local(WORK / key / "run.json"))["settings"]
    run = load(settings)
    check(run.fingerprint == key, "stale inputs or configuration")
    return run


def status(ledger):
    run = ledger.run
    return dict(
        run=run.fingerprint,
        segments=len(run.segments),
        units=len(run.units),
        deterministic_chars=sum(len(p["text"]) for u in run.units.values() for p in u),
        exchange_units=len(ledger.completed),
        exchange_chars=sum(len(p["text"]) for key in ledger.completed for p in run.units[key]),
        decisions=Counter(i["decision"] for i in ledger.issues.values()),
        categories=Counter(i["category"] for i in ledger.issues.values()),
        unresolved=len(ledger.queue()),
        head=ledger.head,
    )


def render(ledger):
    doc, txt = ledger.render()
    folder = local(ledger.run.folder / "reviewed" / ledger.head)
    atomic_write_json(local(folder / "reviewed.json"), seal_artifact(dict(doc, schema_version=1)))
    write_text_atomic(local(folder / "reviewed.txt"), txt)
    return dict(status(ledger), output=str(folder), applied=len(doc["applied"]))


def discover(folder):
    """Only explicit local directories. JSON owns its sibling TXT, including failed pairs."""
    paths = sorted(folder.rglob("*"))
    pairs = {p.with_suffix(".txt") for p in paths if p.suffix == ".json"}
    for path in paths:
        if path.name == "manifest.json" or path.suffix not in {".json", ".txt"}:
            continue
        if path in pairs:
            continue
        yield path


def batch(args):
    path = local(args.path)
    check(not local(WORK).is_relative_to(path), "input includes QA work area")
    directory = path.is_dir()
    check(not directory or not (args.id or args.audio or args.sha256), "single source options")
    manifest = args.manifest or (
        path / "manifest.json" if directory and (path / "manifest.json").is_file() else None
    )
    results, failed = [], False
    for item in discover(path) if directory else [path]:
        try:
            settings = dict(
                path=str(item),
                source_id=args.id,
                expected=args.sha256,
                selected=args.segments,
                mixed=directory,
                **{
                    k: str(local(v)) if v else None
                    for k, v in dict(
                        manifest=manifest,
                        audio=args.audio,
                        policy=args.policy,
                        glossary=args.glossary,
                        provider=args.provider,
                    ).items()
                },
            )
            results.append(prepare(settings, args.action == "inspect"))
        except ERRORS as error:
            failed = True
            results.append(
                dict(input=str(item), blocked=type(error).__name__, reason=message(error))
            )
    check(results, "no supported files")
    return results, failed


def message(error):
    # Do not log untrusted JSON fields, excerpts or arbitrary user data.
    return (
        str(error) if type(error) is ValueError and str(error).isascii() else type(error).__name__
    )


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    for name in ("inspect", "prepare"):
        cmd = sub.add_parser(name)
        cmd.add_argument("path", type=Path)
        for option in ("id", "sha256", "audio", "manifest", "glossary", "provider"):
            cmd.add_argument("--" + option)
        cmd.add_argument("--policy", default=CONFIG / "policy.json")
        cmd.add_argument("--segments", nargs="+", type=int)
    for name in ("resume", "status", "export", "import", "decide", "acoustic", "render"):
        cmd = sub.add_parser(name)
        cmd.add_argument("run")
        if name == "import":
            cmd.add_argument("file", type=Path)
        if name in {"decide", "acoustic"}:
            for arg in ("issue", "decision", "actor", "reason"):
                cmd.add_argument(arg)
    args = cli.parse_args(argv)
    try:
        if args.action in {"inspect", "prepare"}:
            rows, failed = batch(args)
            print(json.dumps(rows))
            return int(failed)
        run = reopen(args.run)
        if args.action == "resume":
            reused = run.prepare()
            result = dict(status(run.ledger()), reused=reused)
        else:
            ledger = run.ledger()
            if args.action == "export":
                folder = local(run.folder / "exchange")
                for uid in run.units:
                    atomic_write_json(local(folder / (uid + ".json")), run.exchange(uid))
                result = dict(status(ledger), exchange=str(folder), prompt=str(PROMPT))
            elif args.action == "render":
                result = render(ledger)
            else:
                if args.action == "import":
                    ledger.ingest(decode(local(args.file).read_bytes()))
                elif args.action == "decide":
                    ledger.decide(args.issue, args.decision, args.actor, args.reason)
                elif args.action == "acoustic":
                    ledger.acoustic(args.issue, args.decision, args.actor, args.reason)
                result = dict(
                    status(ledger),
                    queue=[
                        {
                            k: issue[k]
                            for k in (
                                "issue_id",
                                "priority",
                                "category",
                                "segment_index_1based",
                                "decision",
                                "acoustic_verification",
                                "unit_id",
                                "audio_anchor_s",
                            )
                        }
                        for issue in ledger.queue()
                    ],
                )
        print(json.dumps(result))
        return 0
    except ERRORS as error:
        print(json.dumps(dict(blocked=message(error))), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
