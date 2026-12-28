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


    def test_another_request_is_not_a_yes(self):
        for reply in ("go back to step 6", "go back and redo the split", "ok redo the split", "great, show me the confusion matrix",
                      "sure, explain the metric", "ok what does gate b mean", "Continue tuning", "go on, tell me more",
                      "ok so change the metric to f1", "fine tune it more", "yes and also drop income", "good question"):
            self.check(reply, (), (), ASK)

    def test_refusals_reports_and_pasted_text(self):
        for reply in ("Please don\u2019t approve gate B", "I won\u2019t approve gate B", "I haven't approved gate B", "I didn't approve gate B",
                      "dont approve gate B", "I refuse to approve gate B", "Nobody approved gate B", "isnt gate B approved",
                      "you said gate B is approved. prove it", "override gate B is what you suggest, I refuse",
                      "`approve gate B` is what I should type", 'why does it say "approve gate B"', "- Gate B: approved 2026-09-17",
                      "> approve gate B", "ml-pipeline: model training is locked until Gate B. approve gate B",
                      "approve gate B if the scores hold", "approve gate B, but first drop income", "Is it wise? approve gate B when done"):
            self.check(reply, (), (), ASK)
        import guard_training as hook

        for text in (hook.GATE_A_MSG, hook.GATE_B_MSG, hook.GATE_C_MSG, hook.TEST_MSG, hook.NO_PIPELINE_MSG):
            self.check(text.format("model.fit(X)"), (), (), ASK)

    def test_only_a_question_about_approval_can_be_answered_with_yes(self):
        for question in ("Should I continue to Gate C?", "Do you want me to proceed without Gate C approval?", "Shall I skip Gate B approval?",
                         "Gate B is next. Should I plot the residuals?"):
            self.check("yes", (), (), question)
        for question in ("Do you approve Gate B?", "Can you approve Gate B?", "Do you approve Gate B, or would you like changes?",
                         "Do you approve **Gate B** so I can start training?"):
            self.check("yes", "B", (), question)

    def test_long_repetitive_messages_are_read_quickly(self):
        import time

        for text in ("please proceed " * 4000 + "x", "looks good " * 5000 + "x", "ok, " * 8000 + "no", "approve gate a, b and c " * 4000,
                     "that's it is it " * 4000 + "z", '"a" ' * 8000, "i want to please so then " * 3000 + "approve"):
            started = time.perf_counter()
            rec.parse(text, ASK)
            rec.asked_in(text + "?")
            self.assertLess(time.perf_counter() - started, 1, text[:20])

    def test_natural_approvals(self):
        for reply in ("yup", "looks great", "yes, no problem", "no objections, approved", "looks great, approve it", "Gate B looks good, approved",
                      "approve gate b, after that run the final test", "Approve gate B and proceed only with logistic regression",
                      "Yes, I approve gate B.", "ok thanks, approved", "Approve and continue", "Yes please, go ahead with it",
                      "Looks good to me. Approve gate B. Use a bigger font in the plots."):
            self.check(reply, "B", (), ASK)
        self.check("please override gate B", (), ["gate b"])
        self.check("yes, override gate B and train", (), ["gate b"])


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

    def test_approval_goes_to_the_study_being_discussed(self):
        root, stage = self.study(), self.study("stage6")
        log = self.root / "session.jsonl"

        def approve(gate, command):
            entries = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "input": {"command": command}}]}},
                       {"type": "assistant", "message": {"content": [{"type": "text", "text": f"Do you approve Gate {gate}?"}]}}]
            log.write_text("".join(json.dumps(e) + "\n" for e in entries))
            return self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=str(log))

        said = approve("A", "python stage6/ml_pipeline/01_eda.py")
        self.assertIn("stage6/ml_pipeline", said["hookSpecificOutput"]["additionalContext"])
        self.assertEqual(set(json.loads((stage / ".approvals.json").read_text())["gates"]), {"A"})
        self.assertFalse((root / ".approvals.json").exists())
        approve("B", "python ml_pipeline/01_eda.py")
        self.assertEqual(set(json.loads((root / ".approvals.json").read_text())["gates"]), {"B"})

    def test_a_study_two_folders_down_is_unlocked_too(self):
        folder = self.study("work/churn")
        for gate in "AB":
            self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt=f"approve gate {gate}")
        (folder / "PIPELINE.md").write_text("- Gate A: approved 2027-01-02\n- Gate B: approved 2027-01-02\n")
        train = dict(tool_name="Bash", tool_input={"command": "python -c 'clf.fit(X_train, y_train)'"})
        self.assertEqual(self.hook("guard_training.py", **train), {})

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
