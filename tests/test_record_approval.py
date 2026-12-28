"""Tests for hooks/record_approval.py: python3 -m unittest tests/test_record_approval.py"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HOOKS = Path(__file__).resolve().parent.parent / "hooks"
sys.path.insert(0, str(HOOKS))
import record_approval as rec  # noqa: E402

ASK = "Here is the report.\n\n**Do you approve Gate B?** (yes/no)"


class Parse(unittest.TestCase):
    def check(self, reply, gates=(), overrides=(), question=""):
        with self.subTest(reply=reply, question=question):
            self.assertEqual(rec.parse(reply, question), (list(gates), list(overrides)))

    def test_named_gates(self):
        for reply in ("approve gate b", "Gate B approved", "Gate B is approved.", "go ahead with gate B", "I sign off on Gate B"):
            self.check(reply, "B")
        self.check("Approve gates A and B", "AB")
        self.check("approve gate A, gate B", "AB")
        self.check("I approve all four gates", "ABCD")

    def test_overrides(self):
        self.check("override gate B", (), ["gate b"])
        self.check("Override red flag group-split please", (), ["red flag group-split"])
        self.check("yes", (), ["gate b"], "The risk is leakage. Do you want to override Gate B?")
        self.check("yes", (), ["red flag group-split"], "Do you want to override red flag group-split?")

    def test_a_short_yes_answers_the_last_question(self):
        for reply in ("yes", "Yes!", "ok", "go ahead", "yes, looks great", "Approve (Recommended)", "Yes, continue to training",
                      "I approve", "please proceed", "absolutely", "all good", "looks fine to me", "\U0001F44D"):
            self.check(reply, "B", (), ASK)
        self.check("yes", (), (), "Should I also plot the residuals?")
        self.check("yes", (), (), "Do you approve Gate B? Or should I first drop the outliers?")
        self.check("yes", (), (), "")

    def test_what_is_not_an_approval(self):
        for reply in ("no", "don't approve gate B", "not yet", "is gate B approved?", "what does gate B mean",
                      "approve gate B once you fix the split", "yes but drop income first", "wait", "then we talk about gate B",
                      "just train it", "ok but why", "great, what is gate B?", "I",
                      "yes " + "and here is a long story " * 5):
            self.check(reply, (), (), ASK)


class RoundTrip(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def study(self, where="."):
        folder = self.root / where / "ml_pipeline"
        folder.mkdir(parents=True)
        (folder / "PIPELINE.md").write_text("# Pipeline\n")
        return folder

    def hook(self, script, **payload):
        env = {k: v for k, v in os.environ.items() if not k.startswith("ML_PIPELINE_")}
        proc = subprocess.run([sys.executable, str(HOOKS / script)], input=json.dumps(dict(cwd=str(self.root), **payload)),
                              capture_output=True, text=True, env=env, check=True)
        return json.loads(proc.stdout)

    def test_chat_reply_then_the_line_is_accepted(self):
        folder = self.study()
        log = self.root / "session.jsonl"
        log.write_text(json.dumps({"type": "assistant", "message": {"content": [
            {"type": "text", "text": "The risk is leakage. Do you want to override Gate B?"}]}}) + "\n")
        line = "- Override: Gate B - user approved training 2026-12-27 - reason: demo"
        call = dict(tool_name="Bash", tool_input={"command": f"echo '{line}' >> ml_pipeline/PIPELINE.md"})
        self.assertIn("hookSpecificOutput", self.hook("guard_training.py", **call))
        said = self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=str(log))
        self.assertIn("Override: Gate B", said["hookSpecificOutput"]["additionalContext"])
        self.assertEqual(self.hook("guard_training.py", **call), {})
        with (folder / "PIPELINE.md").open("a") as ledger:
            ledger.write(line + "\n")
        train = dict(tool_name="Bash", tool_input={"command": "python -c 'clf.fit(X_train, y_train)'"})
        self.assertEqual(self.hook("guard_training.py", **train), {})

    def test_question_dialog(self):
        folder = self.study()
        answer = {"questions": [], "answers": {"Do you approve Gate A?": "Approve"}}
        out = self.hook("record_approval.py", hook_event_name="PostToolUse", tool_name="AskUserQuestion", tool_response=answer)
        self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "PostToolUse")
        self.assertEqual(list(json.loads((folder / ".approvals.json").read_text())["gates"]), ["A"])

    def test_answers_accumulate_and_survive_a_corrupt_file(self):
        folder = self.study("work/churn")  # the session is open two folders above the study
        for prompt in ("approve gate A", "approve gate B"):
            self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt=prompt)
        self.assertEqual(set(json.loads((folder / ".approvals.json").read_text())["gates"]), {"A", "B"})
        (folder / ".approvals.json").write_text("oops")
        self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="approve gate C")
        self.assertEqual(set(json.loads((folder / ".approvals.json").read_text())["gates"]), {"C"})

    def test_other_projects_are_left_alone(self):
        self.assertEqual(self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="approve gate A"), {})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_never_blocks_the_message(self):
        proc = subprocess.run([sys.executable, str(HOOKS / "record_approval.py")], input="not json", capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0)
        self.assertIn("ignored", json.loads(proc.stdout)["systemMessage"])

    def test_every_hook_script_exists(self):
        config = json.loads((HOOKS / "hooks.json").read_text())["hooks"]
        commands = [h["command"] for groups in config.values() for group in groups for h in group["hooks"]]
        self.assertEqual(len(commands), 5)
        for command in commands:
            self.assertTrue((HOOKS / command.split("/hooks/")[1].rstrip('"')).is_file(), command)


if __name__ == "__main__":
    unittest.main()
