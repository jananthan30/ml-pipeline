#!/usr/bin/env python3
"""SessionStart hook: tell the agent where the plugin's runtime helpers live.

The skill text cannot know the plugin's install path, so this adds it to the session context
once (~60 tokens). Stdlib only; prints ``{}`` when not running as a plugin.
"""
from __future__ import annotations

import json
import os


def main() -> int:
    root = os.environ.get("CLAUDE_PLUGIN_ROOT", "")
    if not root:
        print("{}")
        return 0
    lib = os.path.join(root, "lib")
    context = (
        f"For a delegated CSV study run {os.path.join(root, 'ml-pipeline')} with --host claude. "
        "ml-pipeline runtime helpers: guard library at "
        f"{os.path.join(lib, 'mlpipeline_guard.py')} - copy it to ml_pipeline/guard.py at step 1 (profile) and use "
        "guard.profile() / guard.eda_figures() / guard.fig() / guard.split() / guard.final_test(); model-selection "
        f"playbook at {os.path.join(root, 'skills', 'ml-pipeline', 'references', 'model-selection.md')} (read at step 3 "
        f"and before Gate B); canary dataset generator at {os.path.join(lib, 'mlpipeline_canary.py')} "
        "(use verdict() for the sampling tolerance). "
        "End each gate report by asking exactly 'Do you approve Gate X?'; the user's yes is recorded and unlocks the gate. "
        f"For an explicitly requested managed study use {os.path.join(lib, 'mlpipeline_agent.py')}."
    )
    print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": context}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
