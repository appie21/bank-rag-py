"""Day 5: the agent as a LangGraph graph.
  python agent.py "How much did I spend on fuel last month?"            rules choose the tool, no key needed
  python agent.py --claude "How much did I spend on fuel last month?"   Claude chooses the tool

  START -> guard -> plan -> run_tool -> check -> END
             |        |--> rules --^ (the model is off, failed, or replied with rubbish)
             |        |--> refuse
             '-----------> refuse -> END"""
import operator
import re
import sys
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent_tools import Refuse, Tools
from api import BLOCKED, INJECTION
from planners import claude_from_env, rules_plan

ACTION = "I can only look things up. I can't move money, make payments or give investment advice."
SCOPE = "I can help with your spending, loan EMIs and the bank's policies. That question is outside those."
FAILED = "Something went wrong while looking that up. Please try again."

# Card (13 to 19 digits, spaces or dashes allowed), Aadhaar, Indian mobile, PAN. Patterns catch common shapes, not all.
PII = [(re.compile(r"\b\d(?:[ -]?\d){12,18}\b"), "[card]"), (re.compile(r"\b\d{4}[ -]?\d{4}[ -]?\d{4}\b"), "[aadhaar]"),
       (re.compile(r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{4}[ -]?\d{5}(?!\d)"), "[phone]"),
       (re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE), "[pan]")]


def mask(text: str) -> str:
    for pattern, label in PII:
        text = pattern.sub(label, text)
    return text


class State(TypedDict, total=False):
    question: str
    chosen: Any                                          # the plan
    note: str                                            # who planned, or why the model was skipped
    answer: str
    steps: Annotated[list[str], operator.add]            # each node's list is ADDED to the old one, not swapped in


def build_agent(tools, model_planner=None):
    """Each node reads the state and returns only what it changed."""

    def guard(s):
        if INJECTION.search(s["question"]):
            return {"answer": BLOCKED, "note": "blocked_input", "steps": ["guard"]}
        return {"question": mask(s["question"]), "steps": ["guard"]}        # the model never sees the card number

    def plan(s):
        chosen, note = model_planner(s["question"]) if model_planner else (None, "no model")
        return {"chosen": chosen, "note": note, "steps": ["plan"]}

    def rules(s):
        return {"chosen": rules_plan(s["question"]), "note": f"rules ({s['note']})", "steps": ["rules"]}

    def run_tool(s):
        try:
            return {"answer": tools.run(s["chosen"], s["question"]), "steps": ["run_tool"]}
        except Exception as e:                           # say sorry to the customer, tell the developer
            print(f"tool failed: {type(e).__name__}: {e}", file=sys.stderr)
            return {"answer": FAILED, "steps": ["run_tool"]}

    def check(s):                                        # last look before the customer sees it
        return {"answer": mask(s["answer"]), "steps": ["check"]}

    def refuse(s):
        answer = s.get("answer") or (ACTION if s["chosen"].refuse == "action" else SCOPE)
        return {"answer": answer, "steps": ["refuse"]}

    def after_guard(s):
        return "refuse" if s.get("answer") else "plan"

    def after_plan(s):
        if s["chosen"] is None:
            return "rules"
        return "refuse" if isinstance(s["chosen"], Refuse) else "run_tool"

    g = StateGraph(State)
    for node in (guard, plan, rules, run_tool, check, refuse):
        g.add_node(node.__name__, node)
    g.add_edge(START, "guard")
    g.add_conditional_edges("guard", after_guard, ["refuse", "plan"])
    g.add_conditional_edges("plan", after_plan, ["rules", "refuse", "run_tool"])
    g.add_conditional_edges("rules", after_plan, ["refuse", "run_tool"])
    g.add_edge("run_tool", "check")
    g.add_edge("check", END)
    g.add_edge("refuse", END)
    return g.compile()


def real_tools():
    loaded = []

    def retriever():
        if not loaded:
            from rag import MeaningRetriever, load_chunks
            loaded.append(MeaningRetriever(load_chunks()))
        return loaded[0]
    return Tools(retriever)


if __name__ == "__main__":
    words = [w for w in sys.argv[1:] if w != "--claude"]
    if not words:
        raise SystemExit('Give a question: python agent.py "How much did I spend on fuel last month?"')
    agent = build_agent(real_tools(), claude_from_env() if "--claude" in sys.argv else None)
    state = agent.invoke({"question": " ".join(words)})
    print("Route:  " + " -> ".join(state["steps"]))
    print("Planner:", state["note"])
    print("Plan:   ", state["chosen"].model_dump_json() if state.get("chosen") else "-")
    print("Answer: ", state["answer"])
