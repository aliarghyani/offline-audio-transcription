"""Offline, source-independent transcript QA. Offsets are segment-local code points."""

import hashlib
import json
import os
import re
import tempfile
from copy import deepcopy
from pathlib import Path

from session_pipeline.artifacts import (
    canonical_json_bytes,
    read_artifact,
    seal_artifact,
)
from session_pipeline.models import utc_timestamp

VERSION = "1.4"
ACCEPTED = {"accepted_editorial", "accepted_contextual", "accepted_human_audio_review"}
PENDING = {"context_candidate", "listen_required", "unresolved"}
EXCHANGE_LEXICAL = {
    "spelling",
    "orthography",
    "punctuation",
    "word_boundary",
    "named_entity",
    "technical_term",
    "terminology",
}
LEXICAL = EXCHANGE_LEXICAL | {
    "lexical_form",
    "book_title",
    "named_entity_derivative",
    "technical_orthography",
}
FIELDS = {
    "segment",
    "start",
    "end",
    "raw",
    "proposed",
    "category",
    "impact",
    "explanation",
    "uncertainty",
    "recommended",
}
RULES = {
    "space_before_punctuation": (r" +[،؛؟]", lambda raw: raw[-1]),
    "arabic_letter": (r"[يك]", lambda raw: {"ي": "ی", "ك": "ک"}[raw]),
}
SIGNALS = {
    "word_boundary": r"(?<!\w)(?:می|نمی) +[\u0621-\u06cc]+",
    "repetition": r"(?<!\w)([\w\u200c]+) +\1(?!\w)",
    "date": r"\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}",
    "number": r"\d+",
    "negation": r"(?<!\w)(?:نه|نیست|نبود|نمی[\w\u200c]*|هرگز)(?!\w)",
    "attribution": r"(?<!\w)(?:گفت|می‌گوید|به گفته|به نقل از)(?!\w)",
    "quotation": r"«[^»\r\n]{1,160}»",
    "unclear_phrase": r"\ufffd{1,20}|[؟?!]{3,20}",
    "omission": r"…|\.{3,}",
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def decode(data):
    def unique(pairs):
        obj = dict(pairs)
        check(len(obj) == len(pairs), "duplicate JSON key")
        return obj

    doc = json.loads(data.decode("utf-8"), object_pairs_hook=unique)
    check(isinstance(doc, dict), "object required")
    canonical_json_bytes(doc)  # Reject non-finite numbers and lone surrogates.
    return doc


def digest(obj):
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def publish(path, obj):
    """Exclusive publication, including under concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(canonical_json_bytes(seal_artifact(dict(obj, schema_version=1))))
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def validate_config(policy, glossary):
    check(policy["version"] == "0.1" and policy["language"] == "fa", "unsupported policy")
    for key, limit in (
        ("max_chars", 16000),
        ("max_segments", 30),
        ("context_chars", 2000),
        ("gap_seconds", 3600),
        ("max_proposals", 100),
    ):
        check(
            type(policy[key]) is int
            and 0 <= policy[key] <= limit
            and (key == "context_chars" or policy[key]),
            "invalid policy bounds",
        )
    check(
        set(policy["editorial_rules"]) <= RULES.keys()
        and not set(policy["semantic_categories"]) & LEXICAL
        and set(policy["semantic_categories"])
        >= (set(SIGNALS) - {"word_boundary"}) | {"semantic", "audio_gap"},
        "invalid policy rules",
    )
    if glossary is None:
        return
    check(
        glossary["version"] and glossary["domain"] and isinstance(glossary["terms"], list),
        "invalid glossary",
    )
    ids = set()
    for term in glossary["terms"]:
        check(
            isinstance(term["id"], str)
            and term["id"]
            and term["id"] not in ids
            and term["preferred"]
            and term["preferred"] not in term["aliases"]
            and term["status"] in {"seed", "approved", "proposed"}
            and isinstance(term["aliases"], list)
            and isinstance(term["evidence"], list)
            and all(
                isinstance(s, str) and s.strip()
                for s in [term["preferred"], *term["aliases"], *term["evidence"]]
            )
            and isinstance(term["context"], str)
            and (term["status"] != "approved" or term["context"].strip() and term["evidence"]),
            "invalid term",
        )
        ids.add(term["id"])


def windows(segments, policy, selected):
    """Each target is a disjoint half-open interval within one original segment."""
    size = policy["max_chars"]
    pieces = []
    for index, segment in enumerate(segments, 1):
        if selected and index not in selected:
            continue
        text = segment["text"]
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                split = text.rfind(" ", start + size // 2, end)
                if split >= 0:
                    end = split + 1
            pieces.append(
                dict(
                    segment=index,
                    segment_id=segment["id"],
                    speaker=segment["speaker"],
                    start=start,
                    end=end,
                    text=text[start:end],
                )
            )
            start = end
    group = []
    length = 0
    for part in pieces:
        if group and (len(group) == policy["max_segments"] or length + len(part["text"]) > size):
            yield group
            group, length = [], 0
        group.append(part)
        length += len(part["text"])
    if group:
        yield group


def candidate(part, match, category, explanation, proposed=None):
    a = part["start"] + match.start()
    return dict(
        segment=part["segment"],
        start=a,
        end=a + len(match[0]),
        raw=match[0],
        proposed=proposed,
        category=category,
        explanation=explanation,
        uncertainty="context-dependent",
        impact="medium",
        recommended="context_candidate",
    )


def in_context(text, start, end, context):
    if not context:
        return True
    for a, b in ((max(0, start - 100), start), (end, min(len(text), end + 100))):
        for match in re.finditer(re.escape(context), text[a:b]):
            first, last = a + match.start(), a + match.end()
            between = text[last:start] if last <= start else text[end:first]
            if whole_word(text, first, last) and not re.search(r"[.؟!؛\r\n]", between):
                return True
    return False


def whole_word(text, start, end):
    return not (
        start
        and re.match(r"[\w\u200c\u064b-\u065f]", text[start - 1])
        or end < len(text)
        and re.match(r"[\w\u200c\u064b-\u065f]", text[end])
    )


def detect(part, policy, glossary, original):
    text = part["text"]
    for rule in policy["editorial_rules"]:
        pattern, replacement = RULES[rule]
        for m in re.finditer(pattern, text):
            yield candidate(
                part,
                m,
                "orthography" if rule == "arabic_letter" else "punctuation",
                rule,
                replacement(m[0]),
            )
    for category, pattern in SIGNALS.items():
        for m in re.finditer(pattern, text):
            yield candidate(part, m, category, "Review context and possible ambiguity")
    for term in (glossary or {}).get("terms", []):
        for alias in term["aliases"]:
            for m in re.finditer(r"(?<![\w\u200c])" + re.escape(alias) + r"(?![\w\u200c])", text):
                a, b = part["start"] + m.start(), part["start"] + m.end()
                if whole_word(original, a, b) and in_context(original, a, b, term["context"]):
                    yield candidate(part, m, "terminology", term["id"], term["preferred"])


def anchor(start, end):
    return {"start": start, "end": end, "accuracy": "approximate"} if start is not None else None


class Run:
    def __init__(
        self,
        root,
        meta,
        segments,
        policy,
        glossary=None,
        provider=None,
        selected=None,
        *,
        trusted_reports=(),
    ):
        validate_config(policy, glossary)
        self.meta, self.segments = meta, segments
        self.policy, self.glossary = policy, glossary
        self.trusted_reports = frozenset(trusted_reports)
        self.provider = (
            provider
            if provider is not None
            else {
                "identity": "manual-exchange",
                "model": None,
                "scope": "local",
                "privacy": "offline",
            }
        )
        check(
            self.provider.keys() == {"identity", "model", "scope", "privacy"}
            and self.provider["scope"] == "local"
            and self.provider["privacy"] == "offline"
            and isinstance(self.provider["identity"], str)
            and self.provider["identity"].strip()
            and all(v is None or isinstance(v, str) and v.strip() for v in self.provider.values()),
            "offline provider configuration required",
        )
        check(
            selected is None
            or isinstance(selected, list)
            and selected
            and all(type(n) is int for n in selected),
            "invalid selection",
        )
        self.selected = sorted(set(selected or []))
        check(
            all(type(n) is int and 1 <= n <= len(segments) for n in self.selected),
            "invalid selection",
        )
        self.fingerprint = digest(
            [
                VERSION,
                meta,
                segments,
                policy,
                glossary,
                self.provider,
                self.selected,
                sorted(self.trusted_reports),
            ]
        )
        self.folder = Path(root) / self.fingerprint
        self.units = {}
        for parts in windows(segments, policy, self.selected):
            uid = digest([self.fingerprint, parts])
            self.units[uid] = parts
        check(self.units, "empty selection")

    def exchange(self, uid):
        parts = self.units[uid]
        a, b = parts[0], parts[-1]
        left, right = self.segments[a["segment"] - 1], self.segments[b["segment"] - 1]
        before, after = left["text"][: a["start"]], right["text"][b["end"] :]
        if not before and a["segment"] > 1:
            before = self.segments[a["segment"] - 2]["text"]
        if not after and b["segment"] < len(self.segments):
            after = self.segments[b["segment"]]["text"]
        limit = self.policy["context_chars"]
        return dict(
            run=self.fingerprint,
            unit=uid,
            provider=self.provider,
            policy=self.policy,
            glossary=self.glossary,
            targets=parts,
            read_only=dict(before=before[-limit:] if limit else "", after=after[:limit]),
        )

    def issue(self, uid, proposal, evidence, *, flag=None):
        check(isinstance(proposal, dict) and proposal.keys() == FIELDS, "proposal schema")
        p = proposal
        n, a, b, raw = (p[k] for k in ("segment", "start", "end", "raw"))
        check(type(n) is int and 1 <= n <= len(self.segments), "segment")
        segment = self.segments[n - 1]
        owned = [part for part in self.units[uid] if part["segment"] == n]
        check(owned, "unowned segment")
        check(
            all(
                isinstance(p[k], str) and p[k].strip() and len(p[k]) <= 500
                for k in ("category", "explanation", "uncertainty", "impact", "recommended")
            ),
            "invalid proposal fields",
        )
        check(
            p["impact"] in {"low", "medium", "high"} and p["recommended"] in PENDING,
            "invalid recommendation",
        )
        category = p["category"]
        check(
            category in LEXICAL or category in self.policy["semantic_categories"],
            "unknown category",
        )
        if evidence["type"] in {"import", "provider"}:
            check(
                category != "audio_gap"
                and (category not in LEXICAL or category in EXCHANGE_LEXICAL),
                "unsupported exchange category",
            )
        proposed = p["proposed"]
        span = None
        if raw is None:
            check(a is None and b is None and proposed is None and flag is not None, "flag only")
        else:
            check(
                type(a) is int
                and type(b) is int
                and isinstance(raw, str)
                and any(part["start"] <= a < b <= part["end"] for part in owned)
                and segment["text"][a:b] == raw,
                "exact span or ownership mismatch",
            )
            check(
                proposed is None
                or isinstance(proposed, str)
                and proposed.strip()
                and proposed != raw
                and len(proposed) <= min(500, len(raw) * 4 + 16)
                and not any(c in proposed for c in "\r\n\0"),
                "invalid replacement",
            )
            span = dict(start_char=a, end_char=b, raw=raw)
        high = category in self.policy["semantic_categories"] or p["impact"] == "high"
        if span and proposed:
            high |= any(
                re.search(pattern, raw + " " + proposed)
                for name, pattern in SIGNALS.items()
                if name not in {"word_boundary", "repetition"}
            )
            high |= bool(re.search(r'[«»"“”]', segment["text"]))
            if evidence["type"] in {"import", "provider"}:
                # The label supplied by the provider cannot authorize a lexical substitution.
                high |= not any(
                    re.fullmatch(RULES[r][0], raw) and RULES[r][1](raw) == proposed
                    for r in self.policy["editorial_rules"]
                )
        priority = (
            "P0"
            if high
            else "P2"
            if category in {"orthography", "spelling", "punctuation"}
            else "P1"
        )
        decision = "listen_required" if high else p["recommended"]
        identity = [
            self.meta["source_id"],
            self.meta["raw_sha256"],
            n,
            span,
            category if not span or proposed is None else None,
            flag,
        ]
        return dict(
            issue_id=digest(identity),
            unit_id=uid,
            segment_index_1based=n,
            segment_id=segment["id"],
            span=span,
            category=category,
            proposed=proposed,
            impact="high" if high else p["impact"],
            priority=priority,
            decision=decision,
            acoustic_verification="unverified",
            accepted_replacement=None,
            reviewer=None,
            policy_version=self.policy["version"],
            audio_anchor_s=flag or anchor(segment["start"], segment["end"]),
            evidence=[
                dict(
                    evidence,
                    explanation=p["explanation"],
                    uncertainty=p["uncertainty"],
                    recommended=p["recommended"],
                )
            ],
            **{
                k: self.meta[k]
                for k in ("source_id", "source_sha256", "raw_sha256", "raw_json_sha256")
            },
        )

    def local(self, uid):
        issues, occupied = [], {}
        for part in self.units[uid]:
            n = part["segment"]
            for p in detect(part, self.policy, self.glossary, self.segments[n - 1]["text"]):
                used = occupied.setdefault(n, set())
                chars = range(p["start"], p["end"])
                if p["proposed"] and not used.isdisjoint(chars):
                    continue
                if p["proposed"]:
                    used.update(chars)
                evidence = {"type": "deterministic", "origin": VERSION}
                if p["category"] == "terminology":
                    evidence["term"] = next(
                        t for t in self.glossary["terms"] if t["id"] == p["explanation"]
                    )
                issues.append(self.issue(uid, p, evidence))
            if part["start"] or n == 1 or self.selected and n - 1 not in self.selected:
                continue
            start = self.segments[n - 2]["end"]
            end = self.segments[n - 1]["start"]
            if start is not None and end - start >= self.policy["gap_seconds"]:
                p = dict(
                    segment=n,
                    raw=None,
                    start=None,
                    end=None,
                    proposed=None,
                    category="audio_gap",
                    impact="high",
                    explanation="gap between segments",
                    uncertainty="silence or missing speech",
                    recommended="listen_required",
                )
                issues.append(
                    self.issue(
                        uid,
                        p,
                        {"type": "deterministic", "origin": VERSION},
                        flag=anchor(start, end),
                    )
                )
        return issues

    def prepare(self):
        reused = 0
        for uid in self.units:
            path = self.folder / "units" / (uid + ".json")
            if path.exists():
                self.read_unit(uid)
                reused += 1
            else:
                publish(path, dict(unit=uid, run=self.fingerprint, issues=self.local(uid)))
        return reused

    def read_unit(self, uid):
        doc = read_artifact(self.folder / "units" / (uid + ".json"))
        check(
            doc["unit"] == uid
            and doc["run"] == self.fingerprint
            and isinstance(doc["issues"], list),
            "stale checkpoint",
        )
        return doc["issues"]

    def proposals(self, doc, origin="import"):
        check(
            isinstance(doc, dict)
            and doc.keys() == {"run", "unit", "provider", "proposals"}
            and doc["run"] == self.fingerprint
            and doc["unit"] in self.units
            and doc["provider"] == self.provider
            and isinstance(doc["proposals"], list)
            and len(doc["proposals"]) <= self.policy["max_proposals"],
            "invalid provider envelope",
        )
        issues = [
            self.issue(doc["unit"], p, {"type": origin, "origin": self.provider})
            for p in doc["proposals"]
        ]
        for i, issue in enumerate(issues):
            check(
                all(
                    other["segment_index_1based"] != issue["segment_index_1based"]
                    or not overlaps(other["span"], issue["span"])
                    for other in issues[:i]
                ),
                "overlapping exchange spans",
            )
        return issues

    def ledger(self):
        return Ledger(self)


def overlaps(a, b):
    return a["start_char"] < b["end_char"] and b["start_char"] < a["end_char"]


def review(issue, decision, actor, reason, run, testimony=None):
    check(all(isinstance(x, str) and x.strip() for x in (actor, reason)), "review provenance")
    check(decision in PENDING | ACCEPTED | {"rejected"}, "invalid decision")
    if decision in ACCEPTED:
        check(issue["span"] and issue["proposed"], "flag cannot be applied")
        check(
            issue["acoustic_verification"] in {"unverified", "human_reported_confirmed"},
            "conflicting acoustic evidence",
        )
    if decision == "accepted_human_audio_review":
        check(
            testimony
            and testimony["reviewer"] == actor
            and testimony["reported_text"]
            and testimony["source"]
            and testimony["listened_interval"],
            "human evidence required",
        )
    elif decision in ACCEPTED:
        check(
            not testimony
            and issue["priority"] != "P0"
            and issue["decision"] == "context_candidate",
            "requires listening",
        )
        span = issue["span"]
        raw, proposed = span["raw"], issue["proposed"]
        text = run.segments[issue["segment_index_1based"] - 1]["text"]
        check(not re.search(r'[«»"“”]', text), "quotation requires listening")
        if decision == "accepted_editorial":
            check(
                issue["category"] in {"orthography", "punctuation"}
                and any(
                    re.fullmatch(RULES[r][0], raw) and RULES[r][1](raw) == proposed
                    for r in run.policy["editorial_rules"]
                ),
                "outside editorial policy",
            )
        else:
            check(
                issue["category"] in {"named_entity", "technical_term", "terminology"}
                and any(
                    t["status"] == "approved"
                    and t["preferred"] == proposed
                    and raw in t["aliases"]
                    and whole_word(text, span["start_char"], span["end_char"])
                    and in_context(text, span["start_char"], span["end_char"], t["context"])
                    and reason in t["evidence"]
                    for t in (run.glossary or {}).get("terms", [])
                ),
                "approved scoped reference required",
            )
    else:
        check(not testimony, "unexpected testimony")
    return dict(
        issue_id=issue["issue_id"],
        previous=issue["decision"],
        decision=decision,
        actor=actor,
        reason=reason,
        testimony=testimony,
        time=utc_timestamp(),
    )


class Ledger:
    """Immutable event files. A concurrent append can only win one sequence slot."""

    def __init__(self, run):
        self.run = run
        self.issues = {}
        self.history = []
        self.completed = set()
        self.head = run.fingerprint
        self.events = run.folder / "ledger"
        for uid in run.units:
            self.add(run.read_unit(uid))
        for index, path in enumerate(sorted(self.events.glob("*.json")), 1):
            doc = read_artifact(path)
            check(
                path.name == f"{index:08}.json"
                and doc["previous"] == self.head
                and doc["run"] == run.fingerprint,
                "broken ledger chain",
            )
            event = doc["event"]
            check(
                event["event_id"] == digest({k: v for k, v in event.items() if k != "event_id"}),
                "event mismatch",
            )
            self.apply(event)
            self.head = doc["artifact_checksum"]

    def add(self, issues):
        for issue in issues:
            key = issue["issue_id"]
            if key in self.issues:
                current = self.issues[key]
                check(current["proposed"] == issue["proposed"], "conflicting proposal")
                check(
                    current["category"] == issue["category"]
                    or (
                        current["category"] == "terminology"
                        and issue["category"] in {"named_entity", "technical_term"}
                    ),
                    "conflicting category",
                )
                if issue["priority"] < current["priority"]:
                    check(current["decision"] not in ACCEPTED, "conflicting risk")
                    current.update(
                        priority=issue["priority"],
                        impact=issue["impact"],
                    )
                if issue["decision"] == "listen_required" or issue["priority"] == "P0":
                    check(current["decision"] not in ACCEPTED, "conflicting decision")
                    if current["decision"] not in {"rejected", "unresolved"}:
                        current["decision"] = "listen_required"
                for evidence in issue["evidence"]:
                    if evidence not in current["evidence"]:
                        current["evidence"].append(evidence)
                continue
            if issue["span"]:
                for other in self.issues.values():
                    if (
                        other["segment_index_1based"] == issue["segment_index_1based"]
                        and other["span"]
                        and overlaps(other["span"], issue["span"])
                    ):
                        check(
                            other["proposed"] is None or issue["proposed"] is None,
                            "overlapping proposals",
                        )
            self.issues[key] = issue

    def check_risk(self):
        """Check both directions, including later changes to a previously rejected flag."""
        for edit in self.issues.values():
            if edit["decision"] not in {"accepted_editorial", "accepted_contextual"}:
                continue
            check(
                not any(
                    other["priority"] == "P0"
                    and other["decision"] != "rejected"
                    and other["segment_index_1based"] == edit["segment_index_1based"]
                    and other["span"]
                    and overlaps(other["span"], edit["span"])
                    for other in self.issues.values()
                ),
                "overlapping sensitive span",
            )

    def apply(self, event):
        if event["type"] in {"exchange", "provider"}:
            unit = event["document"]["unit"]
            check(unit not in self.completed, "unit already reviewed")
            origin = "provider" if event["type"] == "provider" else "import"
            self.add(self.run.proposals(event["document"], origin))
            self.completed.add(unit)
        elif event["type"] == "evidence":
            for issue in event["issues"]:
                check(
                    issue["decision"] in PENDING
                    and issue["accepted_replacement"] is None
                    and issue["acoustic_verification"] == "unverified"
                    and issue["reviewer"] is None,
                    "evidence cannot carry a decision",
                )
                n = issue["segment_index_1based"]
                span = issue["span"]
                check(
                    issue["raw_sha256"] == self.run.meta["raw_sha256"]
                    and issue["raw_json_sha256"] == self.run.meta["raw_json_sha256"]
                    and issue["source_id"] == self.run.meta["source_id"]
                    and issue["source_sha256"] == self.run.meta["source_sha256"]
                    and issue["unit_id"] in self.run.units,
                    "stale evidence",
                )
                check(
                    type(n) is int
                    and any(p["segment"] == n for p in self.run.units[issue["unit_id"]])
                    and self.run.segments[n - 1]["id"] == issue["segment_id"]
                    and issue["policy_version"] == self.run.policy["version"],
                    "invalid evidence ownership",
                )
                if span:
                    a, b = span["start_char"], span["end_char"]
                    check(
                        type(a) is int
                        and type(b) is int
                        and any(
                            p["segment"] == n and p["start"] <= a < b <= p["end"]
                            for p in self.run.units[issue["unit_id"]]
                        )
                        and self.run.segments[n - 1]["text"][a:b] == span["raw"],
                        "invalid evidence span",
                    )
                else:
                    check(issue["proposed"] is None, "flag-only evidence")
            self.add(deepcopy(event["issues"]))
        elif event["type"] == "acoustic":
            issue = self.issues[event["issue_id"]]
            check(
                issue["decision"] not in ACCEPTED
                and issue["audio_anchor_s"]
                and issue["source_sha256"]
                and issue["acoustic_verification"] == event["previous"]
                and event["status"] in {"human_reported_disconfirmed", "inconclusive"}
                and all(
                    isinstance(event[k], str) and event[k].strip() for k in ("actor", "reason")
                ),
                "invalid acoustic report",
            )
            issue["acoustic_verification"] = event["status"]
            issue["evidence"].append(
                dict(
                    type="human_report",
                    origin=event["actor"],
                    explanation=event["reason"],
                    status=event["status"],
                )
            )
        elif event["type"] == "decision":
            issue = self.issues[event["issue_id"]]
            check(event["previous"] == issue["decision"], "stale decision")
            state = event["decision"]
            review(issue, state, event["actor"], event["reason"], self.run, event["testimony"])
            issue.update(
                decision=state,
                reviewer=event["actor"],
                accepted_replacement=issue["proposed"] if state in ACCEPTED else None,
            )
            if state == "accepted_human_audio_review":
                text = self.run.segments[issue["segment_index_1based"] - 1]["text"]
                raw = issue["span"]["raw"]
                offset = issue["span"]["start_char"]
                check(
                    self.run.meta["source_sha256"]
                    and self.run.meta["raw_json_sha256"]
                    and not self.has_decision(issue["issue_id"])
                    and any(
                        e["type"] == "pilot"
                        and digest([e["origin"], e["record"]]) in self.run.trusted_reports
                        and e["record"]["decision"] == state
                        and e["record"]["acoustic_verification"] == "human_reported_confirmed"
                        and e["record"]["episode"] == self.run.meta["source_id"]
                        and e["record"]["segment_start_s"] == issue["audio_anchor_s"]["start"]
                        and e["record"]["segment_end_s"] == issue["audio_anchor_s"]["end"]
                        and e["record"].get("human_review") == event["testimony"]
                        and e["record"]["accepted_replacement"] == issue["proposed"]
                        and e["record"]["raw_json_sha256"] == self.run.meta["raw_sha256"]
                        and e["record"]["source_sha256"] == self.run.meta["source_sha256"]
                        and e["record"]["segment_index_1based"] == issue["segment_index_1based"]
                        and e["record"]["raw"] == issue["span"]["raw"]
                        and e["offsets"] == [offset]
                        and text.rfind(raw) == text.find(raw) == offset
                        for e in issue["evidence"]
                    ),
                    "missing bound human record",
                )
                issue["acoustic_verification"] = "human_reported_confirmed"
                issue["evidence"].append(dict(type="human_report", origin=event["testimony"]))
        else:
            raise ValueError("invalid event")
        self.check_risk()
        self.history.append(event)

    def append(self, kind, **payload):
        event = dict(type=kind, **deepcopy(payload))
        event["event_id"] = digest(event)
        if any(e["event_id"] == event["event_id"] for e in self.history):
            return False
        # Validate a complete batch before publication. Discard failed in-memory state.
        original = self.issues
        self.issues = deepcopy(original)
        try:
            self.apply(event)
            path = self.events / f"{len(self.history):08}.json"
            publish(path, dict(run=self.run.fingerprint, previous=self.head, event=event))
        except BaseException:
            self.issues = original
            if self.history and self.history[-1] is event:
                self.history.pop()
            self.completed = {
                e["document"]["unit"] for e in self.history if e["type"] in {"exchange", "provider"}
            }
            raise
        self.head = read_artifact(path)["artifact_checksum"]
        return True

    def ingest(self, doc):
        return self.append("exchange", document=doc)

    def propose(self, uid, provider):
        """Call an explicitly supplied local provider with one detached review unit."""
        check(uid in self.run.units and uid not in self.completed, "invalid or completed unit")
        check(self.run.provider["identity"] != "manual-exchange", "configure local provider")
        doc = provider(deepcopy(self.run.exchange(uid)))
        check(isinstance(doc, dict) and doc.get("unit") == uid, "wrong provider unit")
        return self.append("provider", document=doc)

    def decide(self, key, decision, actor, reason):
        check(decision != "accepted_human_audio_review", "use verified human evidence import")
        if self.issues[key]["decision"] == decision and self.issues[key]["reviewer"] == actor:
            return False
        return self.append(
            "decision", **review(self.issues[key], decision, actor, reason, self.run)
        )

    def has_decision(self, key):
        return any(e["type"] == "decision" and e["issue_id"] == key for e in self.history)

    def acoustic(self, key, status, actor, reason):
        previous = self.issues[key]["acoustic_verification"]
        if previous == status and status in {"human_reported_disconfirmed", "inconclusive"}:
            return False
        return self.append(
            "acoustic",
            issue_id=key,
            previous=previous,
            status=status,
            actor=actor,
            reason=reason,
            time=utc_timestamp(),
        )

    def queue(self):
        return sorted(
            (i for i in self.issues.values() if i["decision"] in PENDING),
            key=lambda i: (i["priority"], i["segment_index_1based"], i["issue_id"]),
        )

    def render(self):
        output, applied = [], []
        for n, segment in enumerate(self.run.segments, 1):
            text, cursor, pieces = segment["text"], 0, []
            edits = sorted(
                (
                    i
                    for i in self.issues.values()
                    if i["segment_index_1based"] == n and i["decision"] in ACCEPTED
                ),
                key=lambda i: i["span"]["start_char"],
            )
            for edit in edits:
                span = edit["span"]
                a, b = span["start_char"], span["end_char"]
                check(
                    cursor <= a < b <= len(text)
                    and text[a:b] == span["raw"]
                    and edit["source_id"] == self.run.meta["source_id"]
                    and edit["source_sha256"] == self.run.meta["source_sha256"]
                    and edit["raw_sha256"] == self.run.meta["raw_sha256"]
                    and edit["accepted_replacement"] == edit["proposed"],
                    "conflicting edit",
                )
                pieces.extend([text[cursor:a], edit["accepted_replacement"]])
                cursor = b
                applied.append(edit["issue_id"])
            pieces.append(text[cursor:])
            output.append(
                dict(segment, text="".join(pieces), original_index=n, reviewed=bool(edits))
            )
        txt = "".join(s["prefix"] + s["text"] for s in output) + self.run.meta["suffix"]
        document = dict(
            format="derived-transcript",
            verified=False,
            run=self.run.fingerprint,
            coverage={
                key: [{k: p[k] for k in ("segment", "start", "end")} for p in unit]
                for key, unit in self.run.units.items()
            },
            exchange_units=sorted(self.completed),
            provider=self.run.provider,
            glossary_sha256=digest(self.run.glossary) if self.run.glossary else None,
            policy_sha256=digest(self.run.policy),
            source=self.run.meta,
            policy_version=self.run.policy["version"],
            ledger_version=VERSION,
            ledger_head=self.head,
            applied=applied,
            unresolved=[i["issue_id"] for i in self.queue()],
            segments=output,
            issues=list(self.issues.values()),
            history=self.history,
            reviewed_txt_sha256=hashlib.sha256(txt.encode()).hexdigest(),
        )
        return document, txt
