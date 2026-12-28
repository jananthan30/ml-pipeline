#!/usr/bin/env python3
"""Record gate approvals and overrides that the USER gave, in chat or in a question dialog.

Runs on UserPromptSubmit and after AskUserQuestion. ``guard_training.py`` accepts a
``- Gate X: approved`` or ``- Override: ...`` line in PIPELINE.md only when this hook has written the
matching entry to ``ml_pipeline/.approvals.json``. The agent may not write that file.

What counts:
  - a reply made only of agreement ("yes", "looks great, approve it"), when Claude's last question asked
    for exactly that approval or override
  - a sentence that opens by granting it: "approve gate B", "gate B is approved", "override gate B"
Anything else is not consent: refusals, conditions, questions, quoted or pasted text, and replies that
start with "ok" and then ask for something different.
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
from guard_training import APPROVALS_FILE, PIPELINE_REL, find_pipeline, keep_older_gates, studies_below  # noqa: E402

_GATES = r"gates?\s+([a-d](?:\s*(?:,|and|&|\+)+\s*(?:gate\s+)?[a-d])*)\b"
_WHAT = r"(gate\s+[a-d]|red\s+flag\s+[a-z][a-z-]*[a-z]|final\s+test)\b"
_VERB = (r"(?:approve[sd]?|accept(?:ed)?|sign(?:ed)?\s+off(?:\s+on)?|lgtm(?:\s+(?:for|on))?|pass|"
         r"(?:go\s+ahead|proceed|continue|move\s+on)\s+(?:with|past|through|beyond))")
# Words that only agree. "ok redo the split" contains one word that is not here, so it is not a yes.
_AGREE = (r"yes|yep|yup|yeah|y|ok(?:ay)?|sure|absolutely|definitely|perfect|great|fine|good|lgtm|approved?|accept(?:ed)?|"
          r"agreed?|confirm(?:ed)?|override|go\s+(?:ahead|for\s+it|on)|go|do\s+it|(?:sounds|looks|all)\s+(?:good|great|fine)|"
          r"no\s+(?:problems?|issues?|objections?|concerns?)|(?:please\s+)?(?:proceed|continue)|\U0001F44D|\u2705")
_FILLER = (r"please|thanks|thank\s+you|recommended|that'?s|it'?s|it|that|this|is|to\s+me|with\s+(?:it|that|this)|and|so|then|"
           r"i'?m\s+happy|i|" + _GATES + r"|(?:on\s+)?to\s+(?:the\s+)?(?:next\s+(?:step|phase|gate)|training|final\s+test)")
# Both are applied word by word. One pattern over the whole reply would backtrack exponentially on repeated words.
AGREES = re.compile(rf"(?:{_AGREE}|{_FILLER})(?!\w)", re.I)
LEADS = re.compile(rf"(?:{_AGREE}|please|thanks|i'?d\s+like\s+to|i\s+want\s+to|i|let'?s|we\s+can|so|then|and|to\s+me)(?!\w)", re.I)
BETWEEN = re.compile(r"[\s,.!;:()\-\u2013\u2014*]*")
SAYS_YES = re.compile(rf"(?<!\w)(?:{_AGREE})(?!\w)", re.I)
# "override gate B is what you suggest" talks about an override. It does not grant one.
_TALKS_ABOUT = r"(?!\s*(?:is|was|were|would|will|means?|needs?|requires?|should|can|has|had|looks?|seems?)\b)"
APPROVE = re.compile(_VERB + r"\s+(?:the\s+)?" + _GATES + _TALKS_ABOUT, re.I)
APPROVE_ALL = re.compile(_VERB + r"\s+(?:all|every)(?:\s+(?:of\s+)?(?:the\s+)?(?:four|4))?\s+gates?\b" + _TALKS_ABOUT, re.I)
APPROVED = re.compile(_GATES + r"\s*(?:is|are|:)?\s*(?:approved|accepted|signed\s+off|lgtm|good\s+to\s+go|ok(?:ay)?)\b", re.I)
OVERRIDE = re.compile(r"override\s+(?:the\s+)?" + _WHAT + _TALKS_ABOUT, re.I)
REFUSES = re.compile(r"\b(?:not|no|never|nobody|none|neither|without|refuse[sd]?|reject(?:ed)?|den(?:y|ied)|decline[sd]?|wait|hold|stop|"
                     r"cannot|\w+n't|(?:do|wo|ca|is|are|did|does|have|has|was|were|should|would|could)nt)\b", re.I)
CONDITION = re.compile(r"\b(?:if|unless|until|once|when|before|provided|assuming|subject\s+to|as\s+long\s+as|but|except|first|"
                       r"instead|however|although|after\s+(?!that\b|this\b))", re.I)
NO_OBJECTION = re.compile(r"\bno\s+(?:problems?|issues?|objections?|concerns?)\b", re.I)
ASKS_APPROVAL = re.compile(r"\b(?:approv(?:e|al|ed)|sign(?:ed)?[\s-]+off|accept)\b", re.I)
ASKS_OTHERWISE = re.compile(r"\b(?:without|skip|bypass|not|n't|instead|before)\b", re.I)
GATES = re.compile(r"\b" + _GATES, re.I)
ANY_OVERRIDE = re.compile(r"\boverride\s+(?:the\s+)?" + _WHAT, re.I)
QUOTED = re.compile(r"```.*?```|`[^`]*`|\"[^\"\n]*\"|^[ \t]*(?:[-*+>#|]|\d+\.).*$", re.S | re.M)


def _letters(text: str) -> list[str]:
    return [m.upper() for m in re.findall(r"\b[a-d]\b", text, re.I)]


def _sentences(text: str) -> list[str]:
    return [p for p in re.split(r"(?<=[.!?\n;])\s*", text) if p.strip()]


def _norm(what: str) -> str:
    return " ".join(what.lower().split())


def _plain(text: str) -> str:
    """Straight apostrophes and quotes. Phones and macOS type the curly ones."""
    for curly, straight in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"')):
        text = text.replace(curly, straight)
    return text


def _only_agrees(reply: str) -> bool:
    """Every word of the reply is agreement or filler, and at least one is agreement."""
    at = BETWEEN.match(reply).end()
    while at < len(reply):
        word = AGREES.match(reply, at)
        if not word:
            return False
        at = BETWEEN.match(reply, word.end()).end()
    return bool(SAYS_YES.search(reply))


def _opens_with(pattern: re.Pattern, sentence: str) -> re.Match | None:
    """``pattern`` at the start of the sentence, or right after words like "yes, please"."""
    at = BETWEEN.match(sentence).end()
    while True:
        match = pattern.match(sentence, at)
        lead = None if match else LEADS.match(sentence, at)
        if not lead:
            return match
        at = BETWEEN.match(sentence, lead.end()).end()


def asked_in(text: str) -> tuple[list[str], list[str]]:
    """(gates, overrides) that the last question in ``text`` asks the user to grant."""
    questions = [s for s in _sentences(_plain(text).replace("*", "")) if s.rstrip().endswith("?")]
    if not questions or ASKS_OTHERWISE.search(questions[-1]):
        return [], []
    overrides = [_norm(m.group(1)) for m in ANY_OVERRIDE.finditer(questions[-1])]
    if overrides:
        return [], overrides
    gates = GATES.search(questions[-1]) if ASKS_APPROVAL.search(questions[-1]) else None
    return (_letters(gates.group(1)) if gates else []), []


def parse(reply: str, question: str = "") -> tuple[list[str], list[str]]:
    """(gates approved, overrides granted) by this reply to Claude's text ``question``."""
    reply = _plain(reply)
    if "ml-pipeline:" in reply:  # a pasted message from the guard
        return [], []
    said = QUOTED.sub(" ", reply)
    gates: list[str] = []
    overrides: list[str] = []
    for sentence in _sentences(said):
        plain = NO_OBJECTION.sub(" ", sentence)
        if sentence.rstrip().endswith("?") or REFUSES.search(plain) or CONDITION.search(plain):
            continue
        for pattern in (APPROVE, APPROVED):
            match = _opens_with(pattern, sentence)
            gates += _letters(match.group(1)) if match else []
        if _opens_with(APPROVE_ALL, sentence):
            gates += list("ABCD")
        match = _opens_with(OVERRIDE, sentence)
        overrides += [_norm(match.group(1))] if match else []
    if not gates and not overrides and said == reply and _only_agrees(reply):
        gates, overrides = asked_in(question)
        named = GATES.search(reply)
        if named and set(_letters(named.group(1))) != set(gates or [o[-1].upper() for o in overrides]):
            return [], []  # agrees to a different gate than the one in question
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


def state_dir_for(cwd: str, transcript_path: str | None) -> Path | None:
    """The study being discussed: the one this session touched last, else the one at or above ``cwd``."""
    base = Path(cwd).resolve()
    studies = [p.resolve() for p in studies_below(cwd)]
    here = find_pipeline(cwd)
    if len(studies) > 1 or studies and here:
        try:
            recent = "\n".join(Path(transcript_path or "").read_text(encoding="utf-8", errors="replace").splitlines()[-200:])
        except OSError:
            recent = ""
        # The session's own study is written without a folder in front: "python ml_pipeline/01_eda.py".
        last = {here.resolve().parent: max((m.start() for m in re.finditer(r"(?<![\w./-])ml_pipeline/", recent)), default=-1)} if here else {}
        for study in studies:
            name = re.escape(study.parents[1].relative_to(base).as_posix())
            last[study.parent] = max((m.start() for m in re.finditer(rf"(?<![\w-]){name}(?![\w-])", recent)), default=-1)
        best = max(last, key=lambda folder: last[folder])
        if last[best] >= 0:
            return best
    if here:
        return here.parent
    if studies:
        return max(studies, key=lambda p: p.stat().st_mtime).parent
    folder = base / PIPELINE_REL.parent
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
            state_dir = state_dir_for(payload.get("cwd") or os.getcwd(), payload.get("transcript_path")) if gates or overrides else None
            if state_dir is None:
                continue
            keep_older_gates(state_dir)
            record(state_dir, gates, overrides, said, payload.get("session_id"))
            ledger = state_dir / PIPELINE_REL.name
            today = datetime.now().date().isoformat()
            names = ["Gate " + o[-1].upper() if o.startswith("gate") else o for o in overrides]
            lines += [f"- Gate {g}: approved {today}" for g in gates]
            lines += [f"- Override: {n} - user approved {today} - reason: <why>" for n in names]
        if not lines:
            print("{}")
            return 0
        context = f"ml-pipeline: the user's approval is recorded. Add to {ledger}: " + "; ".join(lines)
        event = payload.get("hook_event_name") or "UserPromptSubmit"
        print(json.dumps({"hookSpecificOutput": {"hookEventName": event, "additionalContext": context}}))
    except Exception as exc:  # fail open: never block the user's message
        print(json.dumps({"systemMessage": f"ml-pipeline approval hook error (ignored): {exc}"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
