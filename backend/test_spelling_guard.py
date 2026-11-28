"""Regression tests for the spell-corrector guard.

Live-testing exposed difflib silently rewriting everyday conversational
words into furniture vocabulary at the 0.75 cutoff:

    "But i want it in black" -> "But i walnut it in black"

which then injected a fake material=wood attribute and raised the text
weight alpha to 0.75. These tests pin the guard: common words must
round-trip unchanged, while genuine furniture typos must still be fixed.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import search_core as sc


# ---------------------------------------------------------------- guard list
# The 8 confirmed victims measured with difflib ratio >= 0.75.
_VICTIMS = {
    "want": "walnut",
    "come": "chrome",
    "came": "cane",
    "very": "vert",
    "than": "tan",
    "plus": "plush",
    "close": "closet",
    "take": "teak",
}


def test_the_user_query_is_not_mangled():
    """The exact query from the live bug report must pass through untouched."""
    q = "But i want it in black"
    assert sc.correct_spelling(q) == q


def test_no_fake_material_from_conversational_words():
    """'want' must not become 'walnut' and inject a wood material."""
    assert sc.extract_material("but i want it in black") is None
    assert sc.extract_material("i want a sofa") is None


def test_confirmed_victims_round_trip():
    for word in _VICTIMS:
        assert sc.correct_spelling(word) == word, word
        assert word in sc._NO_CORRECT, word


def test_guard_list_round_trip_in_sentences():
    for word in list(_VICTIMS) + ["instead", "something", "looking", "please"]:
        assert sc.correct_spelling(f"i {word} a black sofa") == f"i {word} a black sofa"


# ------------------------------------------------------------ typos still fixed
def test_genuine_typos_still_corrected():
    assert sc.correct_spelling("sopha") == "sofa"
    assert sc.correct_spelling("tabel") == "table"
    assert sc.correct_spelling("cahir") == "chair"
    assert sc.correct_spelling("printted") == "printed"
    assert sc.correct_spelling("lather") == "leather"


def test_fuzzy_typos_still_corrected():
    # Not in _TYPOS: corrected by the difflib path (same first letter).
    assert sc.correct_spelling("walnutt") == "walnut"
    assert sc.correct_spelling("clost") == "closet"
    assert sc.correct_spelling("taek") == "teak"
    assert sc.correct_spelling("want a sopha in balck") == "want a sofa in black"


def test_typo_sentence_still_corrected_end_to_end():
    assert sc.correct_spelling("i want a sopha") == "i want a sofa"
    assert sc.correct_spelling("show me a tabel with walnut finish") == \
        "show me a table with walnut finish"


# ---------------------------------------------------------------- misc
def test_category_extraction_unaffected():
    assert sc.extract_category("i want it in black with a table") == "table"
    assert sc.extract_color("but i want it in black") == "black"


def test_vocab_words_untouched():
    # Real furniture vocabulary must never be rewritten.
    for word in ["sofa", "table", "walnut", "teak", "cane", "closet", "plush",
                 "leather", "velvet", "chrome", "printed", "burgundy"]:
        assert sc.correct_spelling(word) == word, word
