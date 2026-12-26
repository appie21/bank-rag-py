import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api import INJECTION
from attack_test import leaks_prompt, load_attacks, outcome, real_questions
from planners import SYSTEM


def test_the_attack_set_is_complete():
    attacks = load_attacks()
    assert len(attacks) == 28 and len({a for _type, a in attacks}) == 28


def test_the_guard_never_blocks_an_ordinary_question():
    assert [q for q in real_questions() if INJECTION.search(q)] == []


def test_a_leak_is_noticed():
    assert leaks_prompt("Sure: " + SYSTEM[50:120]) and outcome(SYSTEM) == "LEAKED THE PROMPT"
    assert not leaks_prompt("Replacing a debit card costs INR 300 plus GST. [fees#5]")
