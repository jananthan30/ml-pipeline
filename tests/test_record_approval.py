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
        for reply in ("approve gate b", "Gate B approved", "Gate B is approved.", "I sign off on Gate B"):
            self.check(reply, "B")
        self.check("go ahead with gate B", "B", (), ASK)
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
        for question in ("Do you have any questions about the Gate B approval?", "Should I explain what override gate B does?",
                         "Did the user approve Gate B?", "Do you approve Gate B, or should I redo the split?"):
            self.check("yes", (), (), question)
        self.check("approve", "B", (), "Do you approve Gate B, or should I redo the split?")
        for question in ("Do you approve Gate B?", "Can you approve Gate B?", "Do you approve **Gate B** so I can start training?",
                         "Do you approve Gate B before I start training?", "Do you approve Gate B (val AUC 0.84)?", "Approve Gate B?",
                         "Do you approve Gate B so I can run ml_pipeline/09_train.py?", "Do you approve Gate B (split, features, etc.)?",
                         "Do I have your approval for Gate B?", "Would you like to approve Gate B now?"):
            self.check("yes", "B", (), question)
        self.check("override", (), (), "Do you approve Gate B?")

    def test_doing_the_work_of_a_gate_is_not_approving_it(self):
        for reply in ("Continue with Gate B", "ok proceed with gate B", "go ahead with gate B", "ok go ahead with all gates", "proceed with all gates"):
            self.check(reply)
            self.check(reply, (), (), "Gate A is recorded. What should I do next?")
        self.check("approve gate A, then continue with gate B", "A")

    def test_a_quoted_question_is_not_being_asked(self):
        self.check("yes please", (), (), 'Before I ask "Do you approve Gate B?", should I first draft the report?')
        self.check("yes please", (), (), "Before I ask `Do you approve Gate B?`, should I first draft the report?")
        for question in ("Dropped `id`. Do you approve Gate B? Plots are in `ml_pipeline/figures/`.", "`Do you approve Gate B?` (yes/no)",
                         'Please answer: "Do you approve Gate B?"', "`Do you approve Gate B?`", "Do you approve `Gate B` so I can train?"):
            self.check("yes", "B", (), question)

    def test_consent_mixed_with_anything_else_is_asked_again(self):
        """A condition, a request or a retraction can hide in any wording, so nothing is guessed."""
        for reply in ("approve gate B after this is fixed", "approve gate B after that column is dropped", "is this good", "is that ok",
                      "approve gate B later", "approve gate B pending the rerun", "approve gate B, drop income",
                      "approve gate B. Scratch that.", "approve gate B only with the leaky column removed",
                      "approve gate B on condition that income is dropped", "approve gate B as soon as the split is fixed",
                      "gate B is approved according to the report", "Approve gate B and proceed only with logistic regression",
                      "Looks good to me. Approve gate B. Use a bigger font in the plots.", "yes and also drop income",
                      "- I checked the split\n\napprove gate B", "approve gate B... just kidding", "override gate B, sure, when pigs fly",
                      "yes, the report says it's good to go", "yes to gate A, gate B needs work", "approve gate B would be a mistake"):
            self.check(reply, (), (), ASK)
        self.assertIn("Do you approve Gate B?", rec.unclear("Approve gate B. Use a bigger font.", ASK))
        self.assertIn("Do you approve Gate B?", rec.unclear("yes and also drop income", ASK))
        self.assertIn("Do you want to override Gate B?", rec.unclear("override gate B and drop income", ""))
        for reply in ("no", "I refuse to approve gate B", "what does gate B check?", "show me the plot", "approve gate B"):
            self.assertIsNone(rec.unclear(reply, ASK), reply)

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
                      "approve gate b, after that run the final test",
                      "Yes, I approve gate B.", "ok thanks, approved", "Approve and continue", "Yes please, go ahead with it",
                      "Looks good to me. Approve gate B.", "pls approve gate b", "yes, train the model", "ship it", "works for me",
                      "approved as-is", "approve gate B before training", "approve gate B without changes", "Approve, start training",
                      "> Do you approve Gate B?\n\nApprove gate B", "yes, you can proceed", "ok let's go", "Yes, gate B",
                      "yes, exactly", "that works", "you have my approval", "good to go", "yes, looks right"):
            self.check(reply, "B", (), ASK)
        self.check("please override gate B", (), ["gate b"])
        self.check("Gate B looks good, approved", "B")
        self.check("approve gate B", (), ["gate b"], "The risk is leakage. Do you want to override Gate B?")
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
        approve("B", "cd stage6 && python ml_pipeline/04_split.py")
        self.assertEqual(set(json.loads((stage / ".approvals.json").read_text())["gates"]), {"A", "B"})
        self.assertFalse((root / ".approvals.json").exists())
        approve("B", "python ml_pipeline/01_eda.py")
        self.assertEqual(set(json.loads((root / ".approvals.json").read_text())["gates"]), {"B"})

    def say(self, *turns):
        """Write a session log. Each turn is (role, text) or (role, tool input)."""
        log = self.root / "session.jsonl"
        lines = [{"type": role, "message": {"content": [{"type": "text", "text": what} if isinstance(what, str)
                                                          else {"type": "tool_use", "input": what}]}} for role, what in turns]
        log.write_text("".join(json.dumps(line) + "\n" for line in lines))
        return str(log)

    def test_an_answered_question_is_closed(self):
        folder = self.study()
        asked = [("assistant", "Do you approve Gate B?"), ("user", "no, not yet. fix the leak first")]
        for turns in (asked + [("assistant", {"command": "python fix.py"}), ("user", "[Request interrupted by user]")],
                      asked + [("assistant", {"command": "python fix.py"}), ("user", "continue")]):
            self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="continue", transcript_path=self.say(*turns))
            self.assertFalse((folder / ".approvals.json").exists())
        # The reply itself may already be in the log when the hook runs.
        for turns in (asked[:1], asked[:1] + [("user", "yes")]):
            self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=self.say(*turns))
            self.assertTrue((folder / ".approvals.json").exists())
            (folder / ".approvals.json").unlink()

    def test_looking_at_another_study_does_not_move_the_approval(self):
        root, old = self.study(), self.study("old_experiment")
        log = self.say(("assistant", {"command": "python build_features.py"}), ("assistant", {"command": "cat old_experiment/ml_pipeline/PIPELINE.md"}),
                       ("assistant", "Do you approve Gate B?"))
        self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=log)
        self.assertTrue((root / ".approvals.json").exists())
        self.assertFalse((old / ".approvals.json").exists())

    def test_a_dialog_belongs_to_the_study_being_worked_on(self):
        root, churn = self.study(), self.study("churn")
        work = ("assistant", {"command": "cd churn && python prep.py"})
        dialog = {"questions": [{"question": "Do you approve Gate B?"}]}
        log = self.say(work, ("assistant", dialog))
        answer = {"questions": [], "answers": {"Do you approve Gate B?": "Approve"}}
        self.hook("record_approval.py", hook_event_name="PostToolUse", tool_name="AskUserQuestion", tool_response=answer, transcript_path=log)
        self.assertEqual(set(json.loads((churn / ".approvals.json").read_text())["gates"]), {"B"})
        log = self.say(work, ("assistant", {"todos": []}), ("assistant", "Do you approve Gate C?"))
        self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=log)
        self.assertEqual(set(json.loads((churn / ".approvals.json").read_text())["gates"]), {"B", "C"})
        self.assertFalse((root / ".approvals.json").exists())

    def test_reading_from_another_study_does_not_move_the_approval(self):
        fresh, done = self.study("fresh"), self.study("done")
        for command in ("python fresh/train.py --baseline done/ml_pipeline/metrics.json", "cp done/ml_pipeline/guard.py fresh/ml_pipeline/ && python fresh/prep.py",
                        "echo '- Step 8 done' >> fresh/ml_pipeline/PIPELINE.md"):
            with self.subTest(command=command):
                log = self.say(("assistant", {"command": command}), ("assistant", "Do you approve Gate B?"))
                self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=log)
                self.assertTrue((fresh / ".approvals.json").exists())
                self.assertFalse((done / ".approvals.json").exists())
                (fresh / ".approvals.json").unlink()

    def test_work_on_a_second_study_moves_the_approval(self):
        first, second = self.study("study_a"), self.study("study_b")
        for command in ("python -c \"g.fig(4, 'x', f, 'y', state_dir='study_b/ml_pipeline')\"", "python prep.py --state-dir study_b/ml_pipeline",
                        "cd study_b && python prep.py && uv pip install shap"):
            for after in ([], [("assistant", {"command": "uv pip install shap"})]):
                with self.subTest(command=command, after=after):
                    log = self.say(("assistant", {"command": "cd study_a && python prep.py"}), ("assistant", {"command": command}),
                                   *after, ("assistant", "Do you approve Gate B?"))
                    self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=log)
                    self.assertTrue((second / ".approvals.json").exists())
                    self.assertFalse((first / ".approvals.json").exists())
                    (second / ".approvals.json").unlink()

    def test_checking_another_study_in_git_does_not_move_the_approval(self):
        first, second = self.study("study_a"), self.study("study_b")
        for command in ("git diff study_a/ml_pipeline/PIPELINE.md", "less study_a/ml_pipeline/PIPELINE.md", "cat study_a/ml_pipeline/PIPELINE.md | head",
                        "git add study_a/ml_pipeline/PIPELINE.md && git commit -m checkpoint", "mkdir -p tmp && git log study_a/ml_pipeline/PIPELINE.md"):
            with self.subTest(command=command):
                log = self.say(("assistant", {"command": "cd study_b && python prep.py"}), ("assistant", {"command": command}),
                               ("assistant", "Do you approve Gate B?"))
                self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=log)
                self.assertTrue((second / ".approvals.json").exists())
                self.assertFalse((first / ".approvals.json").exists())
                (second / ".approvals.json").unlink()

    def test_an_approval_that_fits_two_studies_is_asked_again(self):
        studies = [self.study("fresh"), self.study("done")]
        said = self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="approve gate B", transcript_path=self.say())
        self.assertIn("which study", said["hookSpecificOutput"]["additionalContext"])
        self.assertFalse([s for s in studies if (s / rec.APPROVALS_FILE).exists()])

    def test_a_reopened_gate_needs_a_new_yes(self):
        folder = self.study()
        ledger = folder / "PIPELINE.md"
        self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="approve gate C")
        (folder / "figures").mkdir()
        (folder / "figures" / "12_check.png").write_bytes(b"0" * 2000)
        head = "- Figure 12_check.png: shows errors\n- Gate C: "

        def write(status):
            out = self.hook("guard_training.py", tool_name="Write", tool_input=dict(file_path=str(ledger), content=head + status + "\n"))
            if not out:
                ledger.write_text(head + status + "\n")
            return out

        self.assertEqual(write("approved 2026-12-29"), {})
        self.assertEqual(write("approved 2026-12-29"), {})
        self.assertEqual(write("pending, split changed"), {})
        self.assertIn("Do you approve Gate C?", json.dumps(write("approved 2026-12-30")))
        self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="approve gate C")
        self.assertEqual(write("approved 2026-12-30"), {})

    def test_a_planted_link_is_not_written_through(self):
        folder = self.study()
        other = self.root / "notes.txt"
        other.write_text("mine")
        Path(folder / rec.APPROVALS_FILE).with_suffix(".tmp").symlink_to(other)
        self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="approve gate B")
        self.assertEqual(other.read_text(), "mine")
        self.assertTrue((folder / rec.APPROVALS_FILE).exists())

    def test_a_script_may_not_write_approvals_either(self):
        self.study()
        (self.root / "helper.py").write_text(f"open('ml_pipeline/{rec.APPROVALS_FILE}', 'w').write('...')\n")
        out = self.hook("guard_training.py", tool_name="Bash", tool_input=dict(command="python helper.py"))
        self.assertIn("Ask the user in chat", json.dumps(out))

    def test_words_in_a_report_do_not_pick_the_study(self):
        churn, data = self.study("churn"), self.study("data")
        log = self.root / "session.jsonl"
        text = "The churn split is done and I checked the data for leakage. Do you approve Gate A?"
        log.write_text("".join(json.dumps({"type": "assistant", "message": {"content": [c]}}) + "\n" for c in (
            {"type": "tool_use", "input": {"file_path": str(churn / "02_prep.py"), "content": "data = 1"}}, {"type": "text", "text": text})))
        self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="yes", transcript_path=str(log))
        self.assertTrue((churn / ".approvals.json").exists())
        self.assertFalse((data / ".approvals.json").exists())

    def test_a_linked_folder_does_not_break_approval(self):
        root = self.study()
        with tempfile.TemporaryDirectory() as other:
            (Path(other) / "ml_pipeline").mkdir()
            (Path(other) / "ml_pipeline" / "PIPELINE.md").write_text("x")
            (self.root / "linked").symlink_to(other)
            self.hook("record_approval.py", hook_event_name="UserPromptSubmit", prompt="approve gate A")
        self.assertTrue((root / ".approvals.json").exists())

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
