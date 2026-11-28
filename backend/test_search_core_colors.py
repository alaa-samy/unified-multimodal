"""Unit tests for search_core.py color histogram binning and confidence.

Needs only numpy (no torch / FastAPI), so it runs anywhere:

    pytest backend/test_search_core_colors.py
"""
import numpy as np
import pytest

import search_core as sc
from search_core import COLOR_NAMES, CatalogIndex, _CIDX


@pytest.fixture(autouse=True)
def clip_style_ranges(monkeypatch):
    """Pin the relevance ranges so tests do not depend on the ambient
    EMBEDDING_MODEL (SigLIP vs CLIP constants)."""
    monkeypatch.setattr(sc, "TEXT_COS_RANGE", (0.15, 0.35))
    monkeypatch.setattr(sc, "IMAGE_COS_RANGE", (0.50, 0.90))


def _make_matrix(rows, dim=8):
    rng = np.random.default_rng(rows)
    return rng.standard_normal((rows, dim)).astype("float32")


def test_burgundy_basecolour_counts_as_red():
    """Point-2 fix: a 'Burgundy' baseColour label must land in the red family
    bin instead of being dropped (which left the product with an all-zero
    color histogram and zero credit for 'red ...' queries)."""
    products = [
        {"subCategory": "sofa", "baseColour": "Burgundy"},   # fallback label path
        {"subCategory": "sofa", "baseColour": "black"},
    ]
    idx = CatalogIndex(_make_matrix(2), products)

    red_scores = idx.color_scores("red")
    assert red_scores[0] == 1.0, "burgundy item must get full red credit"
    assert red_scores[1] == 0.0

    # and it is not silently lost in the histogram either
    assert idx.H[0, _CIDX["red"]] == 1.0
    assert idx.H.sum(axis=1)[0] == 1.0


def test_color_hist_keys_folded_into_families():
    """Alias keys inside a pre-computed color_hist ('burgundy', 'noir',
    'charcoal', 'cream') are folded into canonical families instead of being
    skipped."""
    products = [{
        "subCategory": "sofa",
        "color_hist": {"burgundy": 0.6, "noir": 0.4},
    }]
    idx = CatalogIndex(_make_matrix(1), products)
    assert idx.H[0, _CIDX["red"]] == 0.6
    assert idx.H[0, _CIDX["black"]] == 0.4
    assert abs(idx.H.sum() - 1.0) < 1e-6


def test_query_alias_burgundy_maps_to_red():
    from search_core import extract_color
    assert extract_color("burgundy leather sofa") == "red"


def test_black_sofa_results_are_not_low_confidence():
    """'search for black sofa' returned 10 black sofas while the UI apologised
    for a weak match, because raw CLIP text cosines on this catalog sit below
    LOW_CONF_REL. When the requested color is confirmed by the products' own
    histograms, the result is NOT low-confidence."""
    # All cosines < the low end of the pinned TEXT range
    vec = np.array([0.20, 0.18, 0.15, 0.10, 0.05, 0.0, 0.0, 0.0], dtype="float32")
    products = [{"subCategory": "sofa", "baseColour": "black"} for _ in range(5)]
    idx = CatalogIndex(np.eye(5, 8, dtype="float32"), products)

    hits, meta = idx.search(text_vec=vec, color="black", category="sofa", top_k=5)
    assert len(hits) == 5
    assert max(h["relevance"] for h in hits) < 0.35          # genuinely weak raw cosine
    assert meta["low_confidence"] is False, (
        "results whose own histograms confirm the requested color must not "
        "be flagged as a weak match"
    )


def test_weak_results_without_color_still_low_confidence():
    """No color requested and low relevance -> low_confidence stays True."""
    vec = np.array([0.20, 0.18, 0.15, 0.10, 0.05, 0.0, 0.0, 0.0], dtype="float32")
    products = [{"subCategory": "sofa", "baseColour": "black"} for _ in range(5)]
    idx = CatalogIndex(np.eye(5, 8, dtype="float32"), products)
    hits, meta = idx.search(text_vec=vec, category="sofa", top_k=5)
    assert meta["low_confidence"] is True


def test_color_mismatch_still_low_confidence():
    """Color requested but results don't actually have it -> stays honest."""
    vec = np.array([0.20, 0.18, 0.15, 0.10, 0.05, 0.0, 0.0, 0.0], dtype="float32")
    products = [{"subCategory": "sofa", "baseColour": "black"} for _ in range(5)]
    idx = CatalogIndex(np.eye(5, 8, dtype="float32"), products)
    hits, meta = idx.search(text_vec=vec, color="red", category="sofa", top_k=5)
    assert max(h["color_match"] for h in hits) < 0.5
    assert meta["low_confidence"] is True


# ---------------------------------------------- model-aware calibration
def test_siglip_ranges_differ_from_clip_ranges(monkeypatch):
    import subprocess, sys, os
    code = "import search_core as s; print(s.TEXT_COS_RANGE, s.IMAGE_COS_RANGE)"
    base_env = {k: v for k, v in os.environ.items() if k != "EMBEDDING_MODEL"}
    out_sig = subprocess.run([sys.executable, "-c", code], capture_output=True,
                             text=True, env={**base_env, "EMBEDDING_MODEL": "google/siglip-base-patch16-224"})
    out_clip = subprocess.run([sys.executable, "-c", code], capture_output=True,
                              text=True, env={**base_env, "EMBEDDING_MODEL": "clip"})
    assert "(0.0, 0.12)" in out_sig.stdout
    assert "(0.18, 0.32)" in out_clip.stdout


# ---------------------------------------------- image-query category priority
def _image_query_index():
    """Catalog where a nightstand-like image query is closer (higher cosine)
    to a sofa row than to table rows, but the nearest-neighbour VOTE strongly
    favours 'table'. Models the 'this but in black' nightstand case."""
    # rows: 7 tables + 3 sofas, 8-dim. Nearest neighbours of the query are
    # tables by vote (7/10), yet a sofa row has the single highest cosine.
    M = np.zeros((10, 8), dtype="float32")
    products = ([{"subCategory": "table", "baseColour": "black"} for _ in range(7)] +
                [{"subCategory": "sofa", "baseColour": "black"} for _ in range(3)])
    for i in range(7):
        M[i, 0] = 0.80          # tables: close to query dir 0
    for j in range(3):
        M[7 + j, 1] = 0.85      # the single closest item is a sofa
    return CatalogIndex(M, products), M


def test_strong_category_vote_outranks_color_boost():
    """'this but in black' with a nightstand photo: black tables must beat
    black sofas even though one sofa has a higher raw cosine - the 7/10
    table vote (7/10 * 6.0 = 4.2 > COLOR_W 4.0) dominates."""
    idx, M = _image_query_index()
    q = np.zeros(8, dtype="float32")
    q[0], q[1] = 0.9, 0.85
    hits, meta = idx.search(image_vec=q, color="black", top_k=10)
    assert meta["inferred_category"] == "table"
    assert meta["category_votes"] == 7
    assert meta["category_boost"] == pytest.approx(4.2)
    top_cats = [idx.products[h["row"]]["subCategory"] for h in hits[:5]]
    assert top_cats.count("table") >= 4, f"tables must dominate: {top_cats}"
    assert idx.products[hits[0]["row"]]["subCategory"] == "table"


def test_vote_threshold_invariants():
    """Design invariant of the vote-scaled category boost: a strong majority
    (>= 7/10) outweighs the colour boost, a borderline majority (6/10) does
    not. (The full geometric behaviour is covered above; tiny synthetic
    catalogs cannot express borderline cases because z-gaps dominate.)"""
    assert sc.CAT_BOOST_MAX * 0.7 > sc.COLOR_W, "7/10 vote must beat color"
    assert sc.CAT_BOOST_MAX * 0.6 < sc.COLOR_W, "6/10 vote must not beat color"


def test_all_color_names_have_families():
    assert set(COLOR_NAMES) == set(_CIDX)
