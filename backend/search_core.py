"""
search_core.py  -  pure search logic (no FastAPI / torch imports, easy to test)

What changed vs. the old main.py
  1. Text queries are matched against the IMAGE embeddings (CLIP text->image),
     not against the useless "Brown Chair" text index.
  2. Text + image (+ voice, which is just text) are fused at SCORE level with
     per-modality z-normalisation, instead of a plain mean of two vectors that
     live in different regions of CLIP space.
  3. Color is a soft boost from a per-product color histogram (computed from the
     object mask, see recompute_metadata.py), not a hard filter on one bad label.
  4. Category words (sofa/couch/wardrobe/closet...) become a hard filter, because
     Pix3D labels are reliable. For image queries the category is inferred from
     the nearest neighbours and applied as a soft boost.
  5. Whole-word color matching (the old code matched "tan" inside "standing").
  6. NEW: material (leather, velvet, wood...) and pattern (printed, striped,
     floral...) extraction. The catalog has no such labels, so these are NOT
     filters - they travel inside the CLIP text embedding and the caller raises
     the text weight (alpha) so they actually influence the ranking. This closes
     the gap where "black leather sofa with printed pattern" degraded to just
     "black sofa".
"""
import os
import re
import difflib
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

# ------------------------------------------------------------------ colors
COLOR_NAMES = ["black", "white", "gray", "brown", "beige", "red", "orange",
               "yellow", "green", "blue", "navy", "purple", "pink"]
_CIDX = {c: i for i, c in enumerate(COLOR_NAMES)}

COLOR_ALIASES = {
    "black": ["black", "noir"], "white": ["white", "blanc"],
    "gray": ["gray", "grey", "silver", "charcoal", "gris"],
    "brown": ["brown", "marron", "chocolate"],
    "beige": ["beige", "tan", "cream", "ivory"],
    "red": ["red", "burgundy", "maroon", "crimson", "rouge"],
    "orange": ["orange"], "yellow": ["yellow", "jaune"],
    "green": ["green", "vert"], "blue": ["blue", "bleu"], "navy": ["navy"],
    "purple": ["purple", "violet"], "pink": ["pink", "rose"],
}
_ALIAS2COLOR = {a: c for c, al in COLOR_ALIASES.items() for a in al}

# partial credit between neighbouring colors (light gray vs white, navy vs blue ...)
_RELATED = {
    "white": {"gray": .4, "beige": .4}, "gray": {"white": .4, "black": .4},
    "black": {"gray": .4, "navy": .3}, "brown": {"beige": .4, "orange": .4},
    "beige": {"white": .4, "brown": .4, "yellow": .2},
    "navy": {"blue": .7, "black": .3}, "blue": {"navy": .7},
    "red": {"pink": .2, "orange": .2}, "pink": {"red": .2, "purple": .2},
    "purple": {"pink": .3, "blue": .2},
    "orange": {"brown": .4, "yellow": .3, "red": .2},
    "yellow": {"orange": .3, "beige": .3}, "green": {},
}
COLOR_SIM = np.eye(len(COLOR_NAMES), dtype=np.float32)
for _c, _rel in _RELATED.items():
    for _o, _w in _rel.items():
        COLOR_SIM[_CIDX[_c], _CIDX[_o]] = _w

# ------------------------------------------------------------------ categories
CATEGORY_SYNONYMS = {
    "sofa": ["sofa", "couch", "loveseat", "settee", "sectional"],
    "chair": ["chair", "armchair", "stool", "recliner", "seat"],
    "table": ["table"],
    "desk": ["desk"],
    "bed": ["bed", "bunk"],
    "bookcase": ["bookcase", "bookshelf", "shelf", "shelves", "shelving"],
    "wardrobe": ["wardrobe", "closet", "cupboard", "armoire", "cabinet", "dresser"],
}
_SYN2CAT = {s: c for c, syns in CATEGORY_SYNONYMS.items() for s in syns}

# ------------------------------------------------------------------ materials (NEW)
# Canonical material name -> surface forms. Used for extraction only; there are
# no material labels in the catalog, so the words stay in the CLIP text query.
MATERIAL_SYNONYMS = {
    "leather": ["leather", "leatherette", "vinyl"],
    "fabric":   ["fabric", "cloth", "textile", "linen", "cotton", "canvas"],
    "velvet":   ["velvet", "velour", "plush"],
    "wood":     ["wood", "wooden", "oak", "walnut", "teak", "pine"],
    "metal":    ["metal", "metallic", "steel", "iron", "aluminum", "aluminium",
                 "chrome", "brass"],
    "glass":    ["glass"],
    "rattan":   ["rattan", "wicker", "cane"],
}
_MAT2NAME = {s: c for c, syns in MATERIAL_SYNONYMS.items() for s in syns}

# ------------------------------------------------------------------ patterns (NEW)
PATTERN_SYNONYMS = {
    "printed":  ["printed", "printted", "print", "patterned", "pattern",
                 "floral", "flower", "flowers", "botanical", "motif"],
    "striped":  ["striped", "stripes", "stripe"],
    "plaid":    ["plaid", "checked", "checkered", "tartan"],
    "solid":    ["solid", "plain"],
}
_PAT2NAME = {s: c for c, syns in PATTERN_SYNONYMS.items() for s in syns}

# ------------------------------------------------------------------ text helpers
_VOCAB = sorted(set(_SYN2CAT) | set(_ALIAS2COLOR) | set(_MAT2NAME) | set(_PAT2NAME))
# Everyday conversational words that fuzzy matching must NEVER touch. Without
# this guard, difflib happily rewrites common speech into furniture vocabulary
# at the 0.75 cutoff (measured: want->walnut 0.80, come->chrome 0.80,
# came->cane 0.89, very->vert 0.80, than->tan 0.75, plus->plush 0.80,
# close->closet 0.77, take->teak 0.80). Each bogus hit then poisons the query
# (e.g. a fake material=wood raising the text weight to 0.75).
_NO_CORRECT = {"read", "reed", "wood", "would", "board", "tablet", "stable",
               "cable", "label", "bead", "teak", "oak", "wide", "wine", "while",
               "whole", "write", "wire", "brow", "rows", "tall", "tell",
               # conversational guard list
               "want", "wants", "come", "comes", "came", "very", "than", "then",
               "plus", "close", "take", "takes", "took", "make", "makes",
               "just", "also", "some", "same", "have", "gone", "done",
               "mine", "this", "that", "there", "here", "when", "what",
               "with", "will", "your", "from", "over", "under", "show",
               "give", "need", "like", "love", "looking", "please",
               "really", "something", "anything", "instead", "about"}
_TYPOS = {"sopha": "sofa", "soaf": "sofa", "coatch": "couch", "wardope": "wardrobe",
          "wardorbe": "wardrobe", "wardrop": "wardrobe", "wardobe": "wardrobe",
          "cahir": "chair", "chiar": "chair", "tabel": "table", "lmap": "lamp",
          "shef": "shelf", "cabnet": "cabinet", "bokcase": "bookcase",
          # NEW: common material/pattern typos
          "printted": "printed", "printtedd": "printed", "pattrn": "pattern",
          "leather": "leather", "lather": "leather", "velwet": "velvet"}


def _words(text: str) -> List[str]:
    return re.findall(r"[a-z]+", (text or "").lower())


def _singular(w: str) -> str:
    if w.endswith("es") and w[:-2] in _SYN2CAT:
        return w[:-2]
    if w.endswith("s") and w[:-1] in _SYN2CAT:
        return w[:-1]
    return w


def correct_spelling(text: str) -> str:
    """Fuzzy-fix misspelled furniture/color/material/pattern words."""
    def repl(m):
        raw, w = m.group(), m.group().lower()
        if w in _TYPOS:
            return _TYPOS[w]
        if len(w) < 4 or w in _VOCAB or w in _NO_CORRECT or _singular(w) in _SYN2CAT:
            return raw
        cands = [v for v in _VOCAB if v[0] == w[0]]          # same first letter only
        hit = difflib.get_close_matches(w, cands, n=1, cutoff=0.75)
        return hit[0] if hit else raw
    return re.sub(r"[A-Za-z]+", repl, text or "")


def extract_color(text: str) -> Optional[str]:
    for w in _words(text):                      # whole words only
        if w in _ALIAS2COLOR:
            return _ALIAS2COLOR[w]
    return None


def extract_category(text: str) -> Optional[str]:
    for w in _words(text):
        w = _singular(w)
        if w in _SYN2CAT:
            return _SYN2CAT[w]
    return None


def extract_material(text: str) -> Optional[str]:
    """NEW: 'black leather sofa' -> 'leather'. None if no material word."""
    for w in _words(text):
        if w in _MAT2NAME:
            return _MAT2NAME[w]
    return None


def extract_pattern(text: str) -> Optional[str]:
    """NEW: 'sofa with printted pattern' -> 'printed'. None if no pattern word."""
    for w in _words(text):
        if w in _PAT2NAME:
            return _PAT2NAME[w]
    return None


# ------------------------------------------------------------------ ranking
COLOR_W = 4.0        # z-units added for a perfect color match
MISC_PENALTY = 1.0   # Pix3D 'misc'/'tool' are noisy classes

# Cosine ranges are MODEL-AWARE because SigLIP and CLIP live on different
# similarity scales (measured on furniture photos, SigLIP-base-patch16-224:
# text-image good match ~0.09, unrelated ~-0.03; image-image unrelated median
# ~0.53, same-category ~0.74, near-duplicate ~0.93). The previous CLIP-tuned
# ranges mapped EVERY SigLIP text cosine to relevance 0 (all scores stuck at
# 13-15%) and saturated image scores at 98-99%.
if "siglip" in os.getenv("EMBEDDING_MODEL", "google/siglip-base-patch16-224").lower():
    TEXT_COS_RANGE = (0.00, 0.12)    # text->image: unrelated <= 0.0, good ~0.09-0.12
    IMAGE_COS_RANGE = (0.60, 0.95)   # image->image: unrelated ~0.53, same-cat ~0.74
else:  # CLIP ViT (EMBEDDING_MODEL=clip -> openai/clip-vit-large-patch14)
    TEXT_COS_RANGE = (0.18, 0.32)    # text->image: unrelated ~0.15-0.20, good ~0.28-0.34
    IMAGE_COS_RANGE = (0.55, 0.92)   # image->image
# Ranges are heuristics - print text_cos/image_cos for a few good and bad
# queries on YOUR data and adjust. z-scores can't be used for confidence:
# the best of 10,000 random items always has z ~ 3.7, even for a nonsense query.
LOW_CONF_REL = 0.35              # best relevance below this => low_confidence

# "...but in black" + photo: the user means THIS ITEM in a different color.
# When the image query's category is inferred from its nearest neighbours,
# the boost scales with the neighbour vote share (n of top-10): a strong
# majority (n>=7) can outweigh the colour boost (COLOR_W), so black tables
# beat black sofas for a nightstand photo; a weak majority (6/10) cannot.
CAT_BOOST_MAX = 6.0


def _rel(x: float, rng) -> float:
    lo, hi = rng
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


def _z(s: np.ndarray) -> np.ndarray:
    return (s - s.mean()) / (s.std() + 1e-8)


class CatalogIndex:
    """Exact search over all catalog image embeddings (10k x 512 = ~20 MB)."""

    def __init__(self, matrix: np.ndarray, products_by_row: List[dict]):
        m = matrix.astype("float32")
        self.M = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)
        self.products = products_by_row
        self.cats = np.array([p.get("subCategory", "").lower() for p in products_by_row])
        H = np.zeros((len(products_by_row), len(COLOR_NAMES)), dtype=np.float32)
        for r, p in enumerate(products_by_row):
            hist = p.get("color_hist") or {p.get("baseColour", ""): 1.0}   # fallback to old label
            for name, frac in hist.items():
                # Fold every color label (e.g. "burgundy", "noir", "charcoal",
                # "cream") into its canonical 13-family bin first, so labels
                # outside COLOR_NAMES are not silently dropped. "burgundy"
                # previously vanished here and its products got zero color
                # credit for "red ..." queries.
                fam = _ALIAS2COLOR.get(str(name).strip().lower())
                if fam in _CIDX:
                    H[r, _CIDX[fam]] += float(frac)
        self.H = H

    def color_scores(self, color: str) -> np.ndarray:
        return np.clip(self.H @ COLOR_SIM[_CIDX[color]], 0.0, 1.0)

    def search(self, text_vec=None, image_vec=None, color: Optional[str] = None,
               category: Optional[str] = None, alpha: float = 0.5, top_k: int = 10):
        if text_vec is None and image_vec is None:
            return [], {}
        s_t = self.M @ text_vec if text_vec is not None else None
        s_i = self.M @ image_vec if image_vec is not None else None

        if s_t is not None and s_i is not None:      # score-level fusion
            base = alpha * _z(s_t) + (1.0 - alpha) * _z(s_i)
        else:
            base = _z(s_t if s_t is not None else s_i)

        final = base.copy()
        meta = {"inferred_category": None}

        if category:                                  # hard filter (labels are reliable)
            final = np.where(self.cats == category, final, -np.inf)
        elif s_i is not None:                         # infer from nearest image neighbours
            top = np.argsort(-s_i)[:10]
            cat, n = Counter(self.cats[top]).most_common(1)[0]
            if n >= 6 and cat not in ("misc", "tool"):
                meta["inferred_category"] = cat
                meta["category_votes"] = int(n)
                cat_boost = CAT_BOOST_MAX * (n / 10.0)
                meta["category_boost"] = float(cat_boost)
                final = final + cat_boost * (self.cats == cat)
        if not category and not meta["inferred_category"]:
            final = final - MISC_PENALTY * np.isin(self.cats, ["misc", "tool"])

        cs = self.color_scores(color) if color else np.zeros(len(self.cats), np.float32)
        final = final + COLOR_W * cs

        order = np.argsort(-final)[:top_k]
        hits = []
        for r in order:
            if not np.isfinite(final[r]):
                continue
            rt = _rel(s_t[r], TEXT_COS_RANGE) if s_t is not None else None
            ri = _rel(s_i[r], IMAGE_COS_RANGE) if s_i is not None else None
            if rt is not None and ri is not None:
                rel = alpha * rt + (1.0 - alpha) * ri
            else:
                rel = rt if rt is not None else ri
            score = 0.85 * rel + 0.15 * float(cs[r]) if color else rel
            hits.append({
                "row": int(r),
                "score": float(score),
                "relevance": float(rel),
                "base_z": float(base[r]),
                "color_match": float(cs[r]),
                "text_cos": float(s_t[r]) if s_t is not None else None,
                "image_cos": float(s_i[r]) if s_i is not None else None,
            })
        if not hits:
            meta["low_confidence"] = True
        elif color is not None and max(h["color_match"] for h in hits) >= 0.5:
            # The requested color is confirmed by the products' own color
            # histograms, so a modest raw CLIP cosine does NOT mean the results
            # are wrong (fixes "black sofa" returning 10 black sofas while the
            # UI apologised for a weak match).
            meta["low_confidence"] = False
        else:
            meta["low_confidence"] = max(h["relevance"] for h in hits) < LOW_CONF_REL
        return hits, meta