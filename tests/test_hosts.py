"""Host contracts. No live provider calls in this suite."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lib"))
import mlpipeline_csv as csv  # noqa: E402
import mlpipeline_gate as gate  # noqa: E402
import mlpipeline_guard as guard  # noqa: E402
import mlpipeline_live as live  # noqa: E402


def response(**overrides):
    message = dict(
        type="result",
        subtype="success",
        is_error=False,
        structured_output={"decision": "PASS", "reason": "Evidence checked."},
        permission_denials=[],
    )
    return subprocess.CompletedProcess([], 0, json.dumps({**message, **overrides}))


class HostTests(unittest.TestCase):
    def test_request(self):
        args = csv.parse(["ask", 'Please predict "unit cost" using "my orders.csv".', "--host", "claude"])
        self.assertEqual((args.csv, args.target, args.host), (Path("my orders.csv"), "unit cost", "claude"))
        self.assertEqual(csv.parse(["run", "x.csv", "--target", "y"]).host, "codex")
        for text in ("predict price", "run shell", "predict price from x.csv and deploy"):
            with self.assertRaises(ValueError):
                csv.request(text)

    @patch("mlpipeline_gate.shutil.which", return_value="claude")
    @patch("mlpipeline_gate.subprocess.run")
    def test_login_without_prompt(self, run, which):
        run.return_value = subprocess.CompletedProcess([], 0, '{"loggedIn":false}')
        with self.assertRaisesRegex(ValueError, "login unavailable"):
            gate.doctor("claude")
        self.assertEqual(run.call_args.args[0], ["claude", "auth", "status", "--json"])

    @patch("mlpipeline_gate.subprocess.run", return_value=response())
    def test_native_claude(self, run):
        answer = gate.review({"gate": "A"}, [], 23, "claude")
        self.assertEqual((answer["decision"], answer["host"]), ("PASS", "claude"))
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[:2], ["claude", "-p"])
        self.assertEqual(cmd[cmd.index("--tools") + 1], "")
        self.assertIn("--strict-mcp-config", cmd)
        self.assertIn("--no-session-persistence", cmd)
        self.assertEqual(run.call_args.kwargs["timeout"], 23)
        self.assertFalse(Path(run.call_args.kwargs["cwd"]).exists())

    @patch("mlpipeline_gate.subprocess.run")
    def test_failed_review_never_switches_hosts(self, run):
        for event in (
            response(is_error=True),
            response(permission_denials=["tool"]),
            response(subtype="error"),
            response(structured_output=None),
            response(structured_output={"decision": "SKIP", "reason": "Unrecognized."}),
            subprocess.CompletedProcess([], 1, "private details"),
        ):
            run.reset_mock()
            run.return_value = event
            with self.assertRaises(ValueError) as caught:
                gate.review({}, [], 3, "claude")
            self.assertNotIn("private details", str(caught.exception))
            run.assert_called_once()
            self.assertEqual(run.call_args.args[0][0], "claude")

    def test_implicit_groups_checked_after_partition(self):
        import pandas as pd

        df = pd.DataFrame({"x": list(range(40)) * 2, "y": list(range(80))})
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            guard, "blind_parts", return_value=("group", [df[:40], df[40:60], df[60:]])
        ):
            with self.assertRaisesRegex(guard.OverlapLeakage, "identical predictor"):
                guard.split(df, target="y", blind=True, state_dir=tmp)

    def test_report_lifecycle_and_escaping(self):
        with tempfile.TemporaryDirectory() as tmp:
            study = SimpleNamespace(root=tmp, steps=[], y="<script>", trials=[], calls=[])
            data = dict(host="claude", gates=[], status="running", seconds=0, ai_calls=0)
            page = Path(tmp) / "index.html"
            live.render(study, data, csv.agent.TITLES, 1)
            self.assertIn('http-equiv="refresh"', page.read_text())
            self.assertIn("Claude Code", page.read_text())
            self.assertNotIn("<script>", page.read_text())
            data.update(status="blocked", reason="Stop <now>")
            live.render(study, data, csv.agent.TITLES)
            self.assertNotIn("http-equiv", page.read_text())
            self.assertIn("Stop &lt;now&gt;", page.read_text())
