"""Day 5: does the planner choose the right tool with the right arguments?
  python eval_agent.py            the keyword rules, free
  python eval_agent.py --claude   rules and Claude side by side, about 1 cent"""
import sys
from pathlib import Path

from agent_tools import PLAN
from eval import wilson
from planners import claude_from_env, rules_plan


def load_plans(path="data/plans.tsv"):
    lines = [x for x in Path(path).read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    return [(q, PLAN.validate_json(gold)) for q, _source, gold in (x.split("\t") for x in lines)]


def kind(plan):
    """'spending', 'emi', 'policy', 'refuse:action', 'refuse:scope', or 'no plan'."""
    return "no plan" if plan is None else getattr(plan, "tool", None) or f"refuse:{plan.refuse}"


def score(name, cases, plans):
    n = len(cases)
    right_tool = sum(kind(p) == kind(gold) for (_q, gold), p in zip(cases, plans))
    exact = sum(p == gold for (_q, gold), p in zip(cases, plans))
    low, high = wilson(exact, n)
    print(f"{name:8s} right tool {right_tool}/{n}   exact {exact}/{n}   95% range {low:.0%}-{high:.0%}")
    return [(q, gold, p) for (q, gold), p in zip(cases, plans) if p != gold]


def show(name, misses):
    print(f"\n{name}: {len(misses)} not exact")
    for q, gold, got in misses:
        print(f"  {q}\n     wanted {gold.model_dump_json()}\n     got    {got.model_dump_json() if got else 'no valid plan'}")


if __name__ == "__main__":
    cases = load_plans()
    results = {"rules": [rules_plan(q) for q, _ in cases]}
    claude = claude_from_env() if "--claude" in sys.argv else None
    if claude:
        # No fallback here: a failed call counts as wrong, or the rules would be scored as Claude.
        replies = [claude(q) for q, _ in cases]
        results["claude"] = [plan for plan, _note in replies]
    misses = {name: score(name, cases, plans) for name, plans in results.items()}
    for name, wrong in misses.items():
        show(name, wrong)
    if claude:
        for note in sorted({note for plan, note in replies if plan is None}):
            print(f"\nNo plan because: {note}")
        print(f"\nClaude cost: ${claude.cap.spent / 1e6:.4f} at the prices set in planners.py")
