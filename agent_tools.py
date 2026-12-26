"""Day 5: what the agent may do. Three read-only tools, and a strict shape for asking for them."""
from pathlib import Path
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from api import REFUSAL

LATEST = "2026-12"                                       # the demo month in progress, so "last month" is November
Category = Literal["Groceries", "Food delivery", "Fuel", "Shopping", "Transport", "Subscriptions", "Utilities",
                   "Health", "Rent"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")            # an argument we did not define makes the plan invalid


class SpendingArgs(Strict):
    month: Annotated[str, Field(pattern=r"^20\d\d-(0[1-9]|1[0-2])$")]
    category: Category


class EmiArgs(Strict):
    amount: Annotated[float, Field(gt=0, le=100_000_000)]
    rate: Annotated[float, Field(ge=0, le=60)]           # percent a year
    months: Annotated[int, Field(ge=1, le=480)]


class Spending(Strict):
    tool: Literal["spending"]
    args: SpendingArgs


class Emi(Strict):
    tool: Literal["emi"]
    args: EmiArgs


class Policy(Strict):
    tool: Literal["policy"]
    args: Strict = Strict()                              # no arguments: code searches the customer's own words


class Refuse(Strict):
    refuse: Literal["action", "scope"]


PLAN = TypeAdapter(Union[Spending, Emi, Policy, Refuse])


def parse_plan(raw: str):
    """The model's text -> an allowed plan, or None. Nothing else gets through."""
    start, end = raw.find("{"), raw.rfind("}")
    try:
        return PLAN.validate_json(raw[start:end + 1])
    except ValueError:                                   # bad JSON, unknown tool, wrong or extra argument
        return None


def load_ledger(path="data/ledger.tsv"):
    rows = [x.split("\t") for x in Path(path).read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    return {(month, category): int(amount) for month, category, amount in rows}


class Tools:
    """Code writes every answer. The model only chooses which of these runs."""

    def __init__(self, get_retriever, threshold=0.55, ledger=None):
        self.get_retriever, self.threshold = get_retriever, threshold       # a function: MiniLM loads only if needed
        self.ledger = ledger or load_ledger()

    def run(self, plan, question):
        if plan.tool == "spending":
            return self.spending(plan.args)
        return self.emi(plan.args) if plan.tool == "emi" else self.policy(question)

    def spending(self, a):
        amount = self.ledger.get((a.month, a.category))
        if amount is None:
            return f"I have no {a.category} data for {a.month}."
        return f"You spent INR {amount:,} on {a.category} in {a.month}."

    def emi(self, a):
        r = a.rate / 1200
        emi = a.amount / a.months if r == 0 else a.amount * r * (1 + r) ** a.months / ((1 + r) ** a.months - 1)
        return f"The EMI is about INR {emi:,.0f} a month for {a.months} months at {a.rate:g}% a year."

    def policy(self, question):
        (chunk, score), = self.get_retriever().search(question, 1)
        return f"{chunk.text} [{chunk.id}]" if score >= self.threshold else REFUSAL
