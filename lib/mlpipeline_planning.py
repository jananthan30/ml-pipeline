"""Shared search policy for managed runs and the bounded benchmark."""
from __future__ import annotations

from mlpipeline_checks import require, text

SLOTS = ("opening", "explore", "alternative")


def validate_plan(plan):
    """The initial three trials must investigate different modeling approaches."""
    require(isinstance(plan, dict) and set(plan) == set(SLOTS), "three planned approaches required")
    families = set()
    for slot in SLOTS:
        proposal = plan[slot]
        require(isinstance(proposal, dict) and all(text(proposal.get(k)) for k in
                ("family", "action", "hypothesis", "check")), "incomplete planned approach")
        family = " ".join(proposal["family"].casefold().split())
        require(family not in families, "planned approaches must have distinct families")
        families.add(family)
    return plan


def reserved(plan, completed):
    """After the exploration slots the scientist can adapt freely within the budget."""
    if plan is None or completed >= len(SLOTS):
        return None
    return plan[SLOTS[completed]]


def memory(run):
    """Expose observed failures as well as successes, even outside the recent event window."""
    return dict(insights=run["insights"], trials=run["experiments"], selected=run["best"])


def search_context(run):
    completed = len(run["experiments"]) - run.get("plan_start", 0)
    plan = run.get("plan")
    required = run.get("correction") if completed == len(SLOTS) else reserved(plan, completed)
    return dict(plan=plan, required=required, memory=memory(run),
                remaining=run["max_experiments"] - len(run["experiments"]))
