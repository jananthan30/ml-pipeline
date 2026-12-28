#!/usr/bin/env python3
"""Record gate approvals and overrides that the USER gave, in chat or in a question dialog.

Runs on UserPromptSubmit and after AskUserQuestion. ``guard_training.py`` accepts a
``- Gate X: approved`` or ``- Override: ...`` line in PIPELINE.md only when this hook has written the
matching entry to ``ml_pipeline/.approvals.json``. The agent may not write that file.

What counts, unless negated, conditional or phrased as a question:
  - "approve gate B", "gate B approved", "go ahead with gate C", "approve all gates"
  - "override gate B", "override red flag group-split", "override final test"
  - a short yes, when Claude's last question asked for exactly that approval or override
Stdlib only. Fails open: it never blocks the user's message.
"""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from guard_training import APPROVALS_FILE, PIPELINE_REL, find_pipeline  # noqa: E402

_GATES = r"gates?\s+([a-d](?:\s*(?:,|and|&|\+)+\s*(?:gate\s+)?[a-d])*)\b"
_VERB = (r"(?:approve[sd]?|accept(?:ed)?|sign(?:ed)?\s+off(?:\s+on)?|lgtm(?:\s+(?:for|on))?|pass|"
         r"(?:go\s+ahead|proceed|continue|move\s+on)\s+(?:with|past|through|to|beyond))")
APPROVE = re.compile(r"\b" + _VERB + r"\s+(?:the\s+)?" + _GATES, re.I)
APPROVED = re.compile(r"\b" + _GATES + r"\s*(?:is|are|:)?\s*(?:approved|accepted|signed\s+off|lgtm|good\s+to\s+go|ok(?:ay)?)\b", re.I)
APPROVE_ALL = re.compile(r"\b" + _VERB + r"\s+(?:all|every)(?:\s+(?:of\s+)?(?:the\s+)?(?:four|4))?\s+gates?\b", re.I)
_WHAT = r"(gate\s+[a-d]|red\s+flag\s+[a-z][a-z-]*[a-z]|final\s+test)\b"
OVERRIDE = re.compile(r"\boverride\s+(?:the\s+)?" + _WHAT, re.I)
NEGATION = re.compile(r"\b(?:not|don'?t|no|never|wait|hold|stop|reject(?:ed)?|den(?:y|ied)|won'?t|can'?t|cannot)\b", re.I)
CONDITION = re.compile(r"\b(?:if|unless|until|once|when|after|before|provided|but|except|first|instead|however|only)\b", re.I)
QUESTION = re.compile(r"^\s*(?:(?:ok(?:ay)?|so|and|but|then)[,\s]+)?(?:is|are|was|were|what|why|how|when|where|which|who|should|shall|"
                      r"can|could|would|will|do|does|did|may|might|explain|tell\s+me|show\s+me|describe)\b", re.I)
YES = re.compile(r"^\W*(?:please\s+|i\s+)?(?:yes|yep|yeah|y|approved?|ok(?:ay)?|go(?:\s+(?:ahead|on))?|proceed|continue|lgtm|"
                 r"sounds\s+good|looks\s+(?:good|fine)|all\s+good|confirm(?:ed)?|do\s+it|agreed?|override|sure|absolutely|"
                 r"definitely|perfect|fine|great)\b|^\s*\U0001F44D", re.I)
ASKS = re.compile(r"\b(?:approv\w*|sign\s+off|proceed|continue|go\s+ahead|move\s+on|pass)\b", re.I)
GATES = re.compile(r"\b" + _GATES, re.I)
MAX_YES_WORDS = 12


def _letters(text: str) -> list[str]:
    return [m.upper() for m in re.findall(r"\b[a-d]\b", text, re.I)]


def _sentences(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[.!?\n;])\s*", text) if p.strip()]


def _norm(what: str) -> str:
    return " ".join(what.lower().split())


def asked_in(text: str) -> tuple[list[str], list[str]]:
    """(gates, overrides) that the last question in ``text`` asks the user to grant."""
    questions = [s for s in _sentences(text) if s.rstrip().endswith("?")]
    if not questions or NEGATION.search(questions[-1]):
        return [], []
    question = questions[-1]
    overrides = [_norm(m.group(1)) for m in OVERRIDE.finditer(question)]
    if overrides:
        return [], overrides
    gates = GATES.search(question) if ASKS.search(question) else None
    return (_letters(gates.group(1)) if gates else []), []


def parse(reply: str, question: str = "") -> tuple[list[str], list[str]]:
    """(gates approved, overrides granted) by this reply to Claude's text ``question``."""
    gates: list[str] = []
    overrides: list[str] = []
    for sentence in _sentences(reply):
        if sentence.rstrip().endswith("?") or QUESTION.match(sentence):
            continue
        if NEGATION.search(sentence) or CONDITION.search(sentence):
            continue
        for pattern in (APPROVE, APPROVED):
            for m in pattern.finditer(sentence):
                gates += _letters(m.group(1))
        if APPROVE_ALL.search(sentence):
            gates += list("ABCD")
        overrides += [_norm(m.group(1)) for m in OVERRIDE.finditer(sentence)]
    short = len(reply.split()) <= MAX_YES_WORDS and "?" not in reply
    if not gates and not overrides and short and YES.match(reply) \
            and not NEGATION.search(reply) and not CONDITION.search(reply):
        gates, overrides = asked_in(question)
    return sorted(set(gates)), sorted(set(overrides))


def last_assistant_text(transcript_path: str | None) -> str:
    """Text of the last assistant message in the session transcript (JSON lines), or ''."""
    try:
        lines = Path(transcript_path or "").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    for line in reversed(lines[-400:]):
        try:
            entry = json.loads(line)
            if entry.get("type") != "assistant":
                continue
            content = entry["message"]["content"]
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if isinstance(content, list):
            content = "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        if isinstance(content, str) and content.strip():
            return content
    return ""


def replies(payload: dict) -> list[tuple[str, str]]:
    """(what the user said, what Claude had asked) for either hook event."""
    if payload.get("hook_event_name") != "PostToolUse":
        return [(str(payload.get("prompt") or ""), last_assistant_text(payload.get("transcript_path")))]
    response = payload.get("tool_response")
    answers = response.get("answers") if isinstance(response, dict) else None
    return [(str(a), str(q)) for q, a in answers.items()] if isinstance(answers, dict) else []


def state_dir_for(cwd: str) -> Path | None:
    """The study this session works on: at or above ``cwd``, otherwise the newest one just below it."""
    found = find_pipeline(cwd)
    if found:
        return found.parent
    below = [p for depth in ("*", "*/*") for p in Path(cwd).glob(f"{depth}/{PIPELINE_REL}")]
    if below:
        return max(below, key=lambda p: p.stat().st_mtime).parent
    here = Path(cwd).resolve() / PIPELINE_REL.parent
    return here if here.is_dir() else None


def record(state_dir: Path, gates: list[str], overrides: list[str], said: str, session: str | None) -> None:
    path = state_dir / APPROVALS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["gates"], data["overrides"] = dict(data["gates"]), dict(data["overrides"])
    except (OSError, ValueError, KeyError, TypeError):
        data = {"version": 1, "gates": {}, "overrides": {}}
    entry = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "said": " ".join(said.split())[:160], "session": session}
    data["gates"].update({g: entry for g in gates})
    data["overrides"].update({o: entry for o in overrides})
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        off = os.environ.get("ML_PIPELINE_ENFORCE", "1").strip().lower() in {"0", "false", "off", "no"}
        lines: list[str] = []
        for said, asked in [] if off else replies(payload):
            gates, overrides = parse(said, asked)
            state_dir = state_dir_for(payload.get("cwd") or os.getcwd()) if gates or overrides else None
            if state_dir is None:
                continue
            record(state_dir, gates, overrides, said, payload.get("session_id"))
            today = datetime.now().date().isoformat()
            names = ["Gate " + o[-1].upper() if o.startswith("gate") else o for o in overrides]
            lines += [f"- Gate {g}: approved {today}" for g in gates]
            lines += [f"- Override: {n} - user approved {today} - reason: <why>" for n in names]
        if not lines:
            print("{}")
            return 0
        context = "ml-pipeline: the user's approval is recorded. Add to ml_pipeline/PIPELINE.md: " + "; ".join(lines)
        event = payload.get("hook_event_name") or "UserPromptSubmit"
        print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": context}}))
    except Exception as exc:  # fail open: never block the user's message
        print(json.dumps({"systemMessage": f"ml-pipeline approval hook error (ignored): {exc}"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
