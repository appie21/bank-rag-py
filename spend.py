"""Day 4: a hard spending cap for model calls. Nothing uses it yet, because this project calls no paid model.
Money is counted in micro-dollars (1 USD = 1,000,000), so there are no rounding surprises."""
import math
import threading


class CapReached(Exception):
    pass


class SpendCap:
    """Reserve the worst case BEFORE the call, then settle with the real token counts after it."""

    def __init__(self, limit_usd, input_per_mtok, output_per_mtok):
        self.limit = round(limit_usd * 1_000_000)
        self.input_price, self.output_price = input_per_mtok, output_per_mtok
        self.spent = self.reserved = 0
        self.lock = threading.Lock()

    def cost(self, tokens_in, tokens_out):
        # dollars per million tokens is the same number as micro-dollars per token
        return math.ceil(tokens_in * self.input_price + tokens_out * self.output_price)

    def reserve(self, prompt, max_tokens):
        worst = self.cost(len(prompt.encode("utf-8")), max_tokens)     # deliberately high: 1 token per byte
        with self.lock:                                  # check and reserve in one step, or two calls both slip in
            if self.spent + self.reserved + worst > self.limit:
                raise CapReached(f"needs up to {worst}, only {self.limit - self.spent - self.reserved} left")
            self.reserved += worst
        return worst

    def settle(self, worst, tokens_in, tokens_out):
        """If a call fails and you cannot tell whether it was billed, do not settle: the money stays reserved."""
        real = self.cost(tokens_in, tokens_out)
        with self.lock:
            self.reserved -= worst
            self.spent += real
        return real
