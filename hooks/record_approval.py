#!/usr/bin/env python3
"""Record gate approvals and overrides that the USER gave, in chat or in a question dialog.

Runs on UserPromptSubmit and after AskUserQuestion. ``guard_training.py`` accepts a
``- Gate X: approved`` or ``- Override: ...`` line in PIPELINE.md only when this hook has written the
matching entry to ``ml_pipeline/.approvals.json``. The agent may not write that file.

A reply is consent only when every word of it is on a short list of agreeing phrases:
  - it names what it grants: "approve gate B", "looks good, gate B is approved", "override gate B"
  - or it only agrees ("yes", "ship it"), and Claude's last question was "Do you approve Gate B?"
A condition, a request or a retraction can hide in any wording, so a reply with other words in it grants
nothing. Claude is then told to deal with the rest and to ask again.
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
from guard_training import (  # noqa: E402
    APPROVALS_FILE, PIPELINE_REL, find_pipeline, keep_older_gates, studies_below, study_worked_on, write_approvals)

_GATES = r"gates?\s+([a-d](?:\s*(?:,|and|&|\+)+\s*(?:gate\s+)?[a-d])*)"
_WHAT = r"(gate\s+[a-d]|red\s+flag\s+[a-z][a-z-]*[a-z]|final\s+test)"
# "Continue with gate B" asks for the work of that phase. It approves only as an answer to the question.
_VERB = r"(?:approve[sd]?|accept(?:ed)?|sign(?:ed)?\s+off(?:\s+on)?|lgtm(?:\s+(?:for|on))?|pass)"
_NEXT = r"(?:the\s+)?(?:next\s+(?:step|phase|gate)|(?:model\s+)?training|final\s+test)"


def _phrase(pattern: str) -> re.Pattern:
    return re.compile(rf"(?:{pattern})(?!\w)", re.I)


# Phrases are matched one after another. A single pattern for the whole reply would backtrack exponentially.
NAMED = _phrase(rf"{_VERB}\s+(?:the\s+)?{_GATES}|{_GATES}\s*(?:is|are|:|looks?)?\s*(?:approved|accepted|signed\s+off|lgtm|good\s+to\s+go)")
ALL_GATES = _phrase(rf"{_VERB}\s+(?:all|every)(?:\s+(?:of\s+)?(?:the\s+)?(?:four|4))?\s+gates?")
OVERRIDE = _phrase(rf"override\s+(?:the\s+)?{_WHAT}")
BARE_GATE = _phrase(rf"(?:with\s+)?{_GATES}")
AGREES = _phrase(
    r"good\s+to\s+go|yes|yep|yup|yeah|yea|y|ok(?:ay)?|k|aye|affirmative|exactly|you\s+have\s+my\s+approval|sure|of\s+course|absolutely|definitely|perfect|excellent|awesome|nice|cool|great|fine|good|"
    r"lgtm|approved?|accept(?:ed)?|agreed?|correct|confirm(?:ed)?|"
    r"(?:sounds|looks|all|we'?re|that'?s|it'?s|this\s+is|that\s+is|it\s+is)\s+(?:good|great|fine|ok(?:ay)?|perfect)|"
    r"(?:looks|sounds|that'?s|this\s+is)\s+(?:right|correct)|all\s+set|"
    r"no\s+(?:problems?|issues?|objections?|concerns?)|(?:that\s+)?works(?:\s+for\s+me)?|ship\s+it|(?:please\s+)?do(?:\s+it)?|i\s+do|"
    r"(?:let'?s\s+|you\s+can\s+|please\s+)?(?:go(?:\s+(?:ahead|for\s+it|on))?|proceed|continue)|let'?s\s+do\s+it|"
    "\U0001F44D|\U0001F44C|\u2705")
FILLER = _phrase(
    rf"please|pls|plz|thanks|thank\s+you|thx|recommended|it|that|this|to\s+me|with\s+(?:it|that|this)|and|so|then|now|i|i'?m\s+happy|"
    rf"as[\s-]+is|(?:without|no)\s+changes|after\s+that|(?:on\s+)?to\s+{_NEXT}|before\s+{_NEXT}|"
    rf"(?:start|begin|run)\s+{_NEXT}|train(?:\s+(?:the|a))?(?:\s+models?)?")
GRANTS_OVERRIDE = _phrase(r"override(?:\s+it)?")
BETWEEN = re.compile(r"[\s,.!;:()\u2013\u2014*]*")
QUOTED_LINE = re.compile(r"^[ \t]*>.*$", re.M)

_YOU = r"(?:do|can|could|will|would)\s+you\s+(?:(?:please|now|also|like\s+to|want\s+to|agree\s+to)\s+)*"
ASKS_GATE = re.compile(
    rf"(?:{_YOU}(?:approve|accept|sign\s+off(?:\s+on)?)|\bdo\s+i\s+have\s+your\s+approval\s+(?:for|of|on|to\s+pass)|^\W*approve)"
    rf"\s+(?:the\s+)?{_GATES}\b", re.I)
ASKS_OVERRIDE = re.compile(rf"(?:{_YOU}|^\W*)override\s+(?:the\s+)?{_WHAT}\b", re.I)
ALTERNATIVE = re.compile(r"\bor\b", re.I)
REFUSES = re.compile(r"\b(?:not|no|never|nobody|none|neither|refuse[sd]?|reject(?:ed)?|den(?:y|ied)|decline[sd]?|wait|hold|stop|"
                     r"cannot|\w+n't|(?:do|wo|ca|is|are|did|does|have|has|was|were|should|would|could)nt)\b", re.I)


def _letters(text: str) -> list[str]:
    return [m.upper() for m in re.findall(r"\b[a-d]\b", text, re.I)]


def _norm(what: str) -> str:
    return " ".join(what.lower().split())


def _plain(text: str) -> str:
    """Straight apostrophes. Phones and macOS type the curly one."""
    return text.replace("\u2019", "'").replace("\u2018", "'")


def _last_question(text: str) -> str:
    """The last sentence that ends in a question mark. A dot inside 0.84 or a file name ends nothing."""
    text = _plain(text).replace("*", "").replace("\u201c", '"').replace("\u201d", '"')
    # "Before I ask `Do you approve Gate B?`, should I ...?" asks something else. The outer question comes later.
    text = re.sub(r"`[^`\n]*`|\"[^\"\n]*\"", lambda m: " " if "?" in m.group(0) and "?" in m.string[m.end():].split("\n")[0] else m.group(0), text)
    sentences = re.split(r"(?<=[.!?])\s+|\n", text.replace("`", ""))
    return next((s.strip() for s in reversed(sentences) if re.search(r"\?\W*$", s)), "")


def asked_in(text: str) -> tuple[list[str], list[str]]:
    """(gates, overrides) that the last question in ``text`` asks the user to grant."""
    question = _last_question(text)
    override = ASKS_OVERRIDE.search(question)
    if override:
        return [], [_norm(override.group(1))]
    gate = ASKS_GATE.search(question)
    return (_letters(gate.group(1)) if gate else []), []


def parse(reply: str, question: str = "") -> tuple[list[str], list[str]]:
    """(gates approved, overrides granted) by this reply to Claude's text ``question``."""
    said = QUOTED_LINE.sub("", _plain(reply)).strip()
    gates: set[str] = set()
    overrides: set[str] = set()
    mentioned: set[str] = set()
    agrees = approves = grants_override = False
    at = BETWEEN.match(said).end()
    while at < len(said):
        for pattern in (OVERRIDE, ALL_GATES, NAMED, AGREES, GRANTS_OVERRIDE, BARE_GATE, FILLER):
            match = pattern.match(said, at)
            if match:
                break
        else:
            return [], []
        if pattern is OVERRIDE:
            overrides.add(_norm(match.group(1)))
        elif pattern is ALL_GATES:
            gates.update("ABCD")
        elif pattern is NAMED:
            gates.update(_letters(match.group(1) or match.group(2)))
        elif pattern is BARE_GATE:
            mentioned.update(_letters(match.group(1)))
        elif pattern is GRANTS_OVERRIDE:
            grants_override = True
        elif pattern is AGREES:
            agrees = True
            approves |= match.group(0).lower().startswith(("approve", "accept"))
        at = BETWEEN.match(said, match.end()).end()
    asked_gates, asked_overrides = asked_in(question)
    if approves and not asked_gates and not asked_overrides:
        gates |= mentioned  # "Gate B looks good, approved" without a question
    if gates and not overrides and {f"gate {g.lower()}" for g in gates} == set(asked_overrides):
        return [], asked_overrides  # "approve gate B" in answer to "Do you want to override Gate B?"
    if gates or overrides:
        return sorted(gates), sorted(overrides)
    asked = set(asked_gates) or {what[-1].upper() for what in asked_overrides if what.startswith("gate")}
    if not (agrees or grants_override) or mentioned and mentioned != asked or grants_override and not asked_overrides:
        return [], []
    if ALTERNATIVE.search(_last_question(question)) and not (approves or grants_override):
        return [], []  # "Do you approve it, or should I redo it?" - "yes" to which?
    return asked_gates, asked_overrides


def unclear(reply: str, question: str = "") -> str | None:
    """What to tell Claude when a reply sounds like consent but holds more than that."""
    said = QUOTED_LINE.sub("", _plain(reply)).strip()
    if "ml-pipeline:" in said or any(parse(reply, question)) or REFUSES.search(said) or said.endswith("?"):
        return None
    override = re.search(rf"\boverride\s+(?:the\s+)?{_WHAT}\b", said, re.I)
    gate = re.search(rf"\b{_VERB}\s+(?:the\s+)?{_GATES}\b", said, re.I)
    asked_gates, asked_overrides = asked_in(question)
    if override:
        what = _norm(override.group(1))
    elif gate:
        what = "gate " + _letters(gate.group(1))[0]
    elif AGREES.match(said) and (asked_gates or asked_overrides):
        what = "gate " + asked_gates[0] if asked_gates else asked_overrides[0]
    else:
        return None
    name = "Gate " + what[-1].upper() if what.startswith("gate") else what
    ask = f"Do you want to override {name}?" if override or asked_overrides and not gate else f"Do you approve {name}?"
    return ("ml-pipeline: no approval was recorded, because the user's message also says other things. "
            f"Deal with those first, then ask exactly `{ask}` and wait for a plain yes.")


def _entries(transcript_path: str | None, roles: tuple[str, ...] = ("assistant",)) -> list[dict]:
    """The end of the session transcript (JSON lines), newest first."""
    try:
        lines = Path(transcript_path or "").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    entries = []
    for line in reversed(lines[-400:]):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict) and entry.get("type") in roles and isinstance(entry.get("message"), dict):
            entries.append(entry)
    return entries


def _parts(entry: dict) -> list[dict]:
    content = entry["message"].get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [p for p in content or [] if isinstance(p, dict)] if isinstance(content, list) else []


def last_assistant_text(transcript_path: str | None) -> str:
    """What Claude said since the user's previous message. An older question has had its answer."""
    seen = False
    for entry in _entries(transcript_path, ("assistant", "user")):
        text = "\n".join(str(p.get("text", "")) for p in _parts(entry) if p.get("type") == "text")
        if entry["type"] == "assistant":
            seen = True
            if text.strip():
                return text
        elif seen and text.strip() and not entry.get("isMeta"):
            return ""  # before Claude's turn the log may already hold the reply being read now
    return ""


def replies(payload: dict) -> list[tuple[str, str]]:
    """(what the user said, what Claude had asked) for either hook event."""
    if payload.get("hook_event_name") != "PostToolUse":
        return [(str(payload.get("prompt") or ""), last_assistant_text(payload.get("transcript_path")))]
    response = payload.get("tool_response")
    answers = response.get("answers") if isinstance(response, dict) else None
    return [(str(a), str(q)) for q, a in answers.items()] if isinstance(answers, dict) else []


def state_dir_for(cwd: str, transcript_path: str | None) -> Path | None:
    """The study in question: the last one a tool call did work in. None when there is none or no telling which."""
    here, below = find_pipeline(cwd), studies_below(cwd)
    if below and (here or len(below) > 1):
        for entry in _entries(transcript_path):
            for part in reversed(_parts(entry)):
                if part.get("type") == "tool_use" and isinstance(part.get("input"), dict):
                    study = study_worked_on(part["input"], str(entry.get("cwd") or cwd))
                    if study:
                        return study.parent
    if here:
        return here.parent
    if below:
        return below[0].parent if len(below) == 1 else None
    folder = Path(cwd).resolve() / PIPELINE_REL.parent
    return folder if folder.is_dir() else None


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
    write_approvals(path, data)


def main() -> int:
    try:
        payload = json.load(sys.stdin)
        off = os.environ.get("ML_PIPELINE_ENFORCE", "1").strip().lower() in {"0", "false", "off", "no"}
        notes: list[str] = []
        for said, asked in [] if off else replies(payload):
            gates, overrides = parse(said, asked)
            hint = None if gates or overrides else unclear(said, asked)
            if not (gates or overrides or hint):
                continue
            cwd = payload.get("cwd") or os.getcwd()
            state_dir = state_dir_for(cwd, payload.get("transcript_path"))
            if state_dir is None:
                if not hint and studies_below(cwd):
                    notes.append("ml-pipeline: no approval was recorded, because this folder holds several studies and nothing shows "
                                 "which study is meant. Note the last finished step in that study's PIPELINE.md, then ask again.")
                continue
            if hint:
                notes.append(hint)
                continue
            keep_older_gates(state_dir)
            record(state_dir, gates, overrides, said, payload.get("session_id"))
            today = datetime.now().date().isoformat()
            names = ["Gate " + o[-1].upper() if o.startswith("gate") else o for o in overrides]
            lines = [f"- Gate {g}: approved {today}" for g in gates]
            lines += [f"- Override: {n} - user approved {today} - reason: <why>" for n in names]
            notes.append(f"ml-pipeline: the user's approval is recorded. Add to {state_dir / PIPELINE_REL.name}: " + "; ".join(lines))
        if not notes:
            print("{}")
            return 0
        event = payload.get("hook_event_name") or "UserPromptSubmit"
        print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": "\n".join(notes)}}))
    except Exception as exc:  # fail open: never block the user's message
        print(json.dumps({"systemMessage": f"ml-pipeline approval hook error (ignored): {exc}"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
