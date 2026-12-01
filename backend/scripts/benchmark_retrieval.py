"""Reproduce the paper's label-based retrieval comparison (Table II).

Protocol (camera-ready paper, Section "Evaluation"):
  - 30 text queries of the form "colour + category" (e.g. "black sofa"),
    built from catalog label groups with at least three products;
  - both systems share the same frozen encoder, the same catalog and the
    same query set, so ONLY the ranking rules differ:
      * proposed: the deployed pipeline (spelling correction, colour and
        category extraction, colour-similarity boost, misc/tool penalty,
        confidence rules) via search_core.CatalogIndex.search();
      * text-only ablation: raw CLIP text-embedding cosine ranking with no
        re-ranking rules;
  - metrics: Precision@5, nDCG@10 (binary relevance defined by colour and
    category labels), mean per-query latency (ms);
  - paired t-test (29 degrees of freedom) over the 30 per-query scores.

Usage (from backend/ with the data/ and index artifacts present):
    EMBEDDING_MODEL=clip python scripts/benchmark_retrieval.py
    python scripts/benchmark_retrieval.py --build-queries   # (re)write the fixed query set

The fixed query set is stored in backend/evaluation/queries_30.json so the
experiment is exactly repeatable; results are written to
backend/evaluation/benchmark_results.json and printed as a paste-ready table.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

DATA_DIR = BACKEND_DIR / "data"
EVAL_DIR = BACKEND_DIR / "evaluation"
QUERIES_PATH = EVAL_DIR / "queries_30.json"
RESULTS_PATH = EVAL_DIR / "benchmark_results.json"

N_QUERIES = 30
MIN_GROUP_SIZE = 3
K_PRECISION = 5
K_NDCG = 10


def load_catalog_and_model():
    import faiss  # noqa: F401  (required to read the index)
    from embedding_backend import DEFAULT_MODEL, encode_text, load_embedding_model
    from search_core import CatalogIndex

    import torch

    products = json.loads((DATA_DIR / "clean_products.json").read_text(encoding="utf-8"))
    index = faiss.read_index(str(DATA_DIR / "image_index.faiss"))
    id_map = np.load(str(DATA_DIR / "id_map.npy"))
    matrix = index.reconstruct_n(0, index.ntotal)          # same path as main.py
    rows = [products[int(pid)] for pid in id_map]

    # The index must have been built with the SAME encoder this benchmark uses;
    # a SigLIP-built index queried with CLIP text vectors would silently
    # produce meaningless scores (different embedding spaces).
    meta_path = DATA_DIR / "index_metadata.json"
    if meta_path.exists():
        recorded = json.loads(meta_path.read_text(encoding="utf-8")).get("embedding_model", "")
    else:
        recorded = "(no index_metadata.json -- rebuild the index to record it)"
    expected = "openai/clip-vit-large-patch14" if DEFAULT_MODEL in ("clip",) else DEFAULT_MODEL
    if recorded != expected:
        raise SystemExit(
            f"[BENCH] ABORT: the image index was built with '{recorded}' but this "
            f"benchmark would query it with '{expected}'. Rebuild first:\n"
            f"    EMBEDDING_MODEL={'clip' if DEFAULT_MODEL == 'clip' else DEFAULT_MODEL} "
            f"python preprocess_pix3d.py\n"
            f"(cross-encoder queries would silently produce garbage numbers.)"
        )
    catalog = CatalogIndex(matrix, rows)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if "clip-vit-large" in DEFAULT_MODEL or DEFAULT_MODEL == "clip":
        print("[BENCH] loading CLIP ViT-L/14 ... (first run downloads ~1.7 GB; "
              "cached afterwards -- watch ~/.cache/huggingface if this seems stuck)",
              flush=True)
    else:
        print(f"[BENCH] loading embedding model {DEFAULT_MODEL} ...", flush=True)
    model, processor, model_name = load_embedding_model(device)
    print(f"[BENCH] model ready: {model_name} | catalog={len(rows)} | device={device}", flush=True)
    return catalog, model, processor, model_name, encode_text, device


def canonical_color(name: str) -> str:
    """Fold any colour label into its canonical family (burgundy -> red)."""
    from search_core import _ALIAS2COLOR

    n = str(name).strip().lower()
    return _ALIAS2COLOR.get(n, n)


def build_query_set(products: list[dict]) -> list[dict]:
    """Deterministically pick 30 "colour + category" queries from label
    groups (colour x category) containing at least MIN_GROUP_SIZE products."""
    groups: dict[tuple[str, str], list[str]] = {}
    for p in products:
        color, cat = str(p.get("baseColour", "")).strip().lower(), str(p.get("subCategory", "")).strip().lower()
        if color and cat:
            groups.setdefault((color, cat), []).append(p["id"])
    eligible = sorted(
        (c, cat, ids) for (c, cat), ids in groups.items() if len(ids) >= MIN_GROUP_SIZE
    )
    if len(eligible) < N_QUERIES:
        raise SystemExit(f"only {len(eligible)} eligible label groups; need {N_QUERIES}")
    # deterministic order: largest groups first, then alphabetical
    eligible.sort(key=lambda t: (-len(t[2]), t[0], t[1]))
    queries = [
        {"query": f"{color} {category}", "color": canonical_color(color),
         "category": category, "group_size": len(ids)}
        for color, category, ids in eligible[:N_QUERIES]
    ]
    return queries


def relevance(product: dict, color: str, category: str) -> int:
    """Binary label-based relevance: same canonical colour family AND category."""
    pc = canonical_color(product.get("baseColour", ""))
    return int(pc == color and str(product.get("subCategory", "")).lower() == category)


def precision_at_k(ranked_rows: list[int], rows: list[dict], color: str, category: str, k: int) -> float:
    top = ranked_rows[:k]
    return sum(relevance(rows[r], color, category) for r in top) / k


def ndcg_at_k(ranked_rows: list[int], rows: list[dict], color: str, category: str, k: int) -> float:
    dcg = sum(
        relevance(rows[r], color, category) / math.log2(i + 2)
        for i, r in enumerate(ranked_rows[:k])
    )
    n_rel = min(k, sum(relevance(rows[r], color, category) for r in range(len(rows))))
    if n_rel == 0:
        return 0.0
    idcg = sum(1 / math.log2(i + 2) for i in range(n_rel))
    return dcg / idcg


def run(catalog, model, processor, model_name, encode_text, device, queries):
    from search_core import extract_category, extract_color

    M = catalog.M  # normalized catalog matrix (identical serving path)
    per_query = []
    encode_ms_all = []
    for q in queries:
        text = q["query"]

        # Encode ONCE per query, OUTSIDE both timers. The paper's reported
        # latency (~209 ms proposed / ~199 ms text-only) is warm server-side
        # RANKING time on a hosted GPU serving instance; embedding a query
        # with CLIP ViT-L/14 on CPU takes seconds and would contaminate the
        # measurement. Both systems share the same embedding step, so timing
        # only the ranking isolates exactly what differs between them.
        t0 = time.perf_counter()
        vec = encode_text(model, processor, [text], device)[0]
        vec = vec / (np.linalg.norm(vec) + 1e-9)
        encode_ms_all.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        hits, meta = catalog.search(
            text_vec=vec,
            color=extract_color(text),
            category=extract_category(text),
            top_k=K_NDCG,
        )
        t_proposed = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        raw_order = np.argsort(-(M @ vec))[:K_NDCG]
        t_ablation = (time.perf_counter() - t0) * 1000.0

        proposed_rows = [h["row"] for h in hits][:K_NDCG]
        ablation_rows = [int(r) for r in raw_order]
        per_query.append({
            "query": text,
            "proposed_p5": precision_at_k(proposed_rows, catalog.products, q["color"], q["category"], K_PRECISION),
            "ablation_p5": precision_at_k(ablation_rows, catalog.products, q["color"], q["category"], K_PRECISION),
            "proposed_ndcg": ndcg_at_k(proposed_rows, catalog.products, q["color"], q["category"], K_NDCG),
            "ablation_ndcg": ndcg_at_k(ablation_rows, catalog.products, q["color"], q["category"], K_NDCG),
            "proposed_ms": round(t_proposed, 1),
            "ablation_ms": round(t_ablation, 1),
        })
    return per_query, encode_ms_all


def paired_t(diffs: list[float]) -> tuple[float, float | None]:
    """Return (t statistic, p-value or None). p needs scipy; t never does."""
    d = np.asarray(diffs, dtype=np.float64)
    n = len(d)
    sd = d.std(ddof=1)
    if sd == 0:
        return 0.0, None
    t = float(d.mean() / (sd / math.sqrt(n)))
    p = None
    try:
        from scipy import stats as _stats
        p = float(2 * _stats.t.sf(abs(t), df=n - 1))
    except ImportError:
        pass
    return t, p


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-queries", action="store_true",
                    help="(re)generate the fixed 30-query set from the catalog, then exit")
    args = ap.parse_args()

    products = json.loads((DATA_DIR / "clean_products.json").read_text(encoding="utf-8"))
    EVAL_DIR.mkdir(exist_ok=True)

    if args.build_queries or not QUERIES_PATH.exists():
        queries = build_query_set(products)
        QUERIES_PATH.write_text(json.dumps(queries, indent=2), encoding="utf-8")
        print(f"[BENCH] wrote {len(queries)} fixed queries -> {QUERIES_PATH}", flush=True)
        if args.build_queries:
            return
    queries = json.loads(QUERIES_PATH.read_text(encoding="utf-8"))
    print(f"[BENCH] fixed query set: {len(queries)} queries from {QUERIES_PATH.name}", flush=True)

    catalog, model, processor, model_name, encode_text, device = load_catalog_and_model()
    per_query, encode_ms_all = run(catalog, model, processor, model_name, encode_text, device, queries)

    def mean(xs):
        return sum(xs) / len(xs)

    p5_prop = [r["proposed_p5"] for r in per_query]
    p5_abl = [r["ablation_p5"] for r in per_query]
    nd_prop = [r["proposed_ndcg"] for r in per_query]
    nd_abl = [r["ablation_ndcg"] for r in per_query]
    ms_prop = [r["proposed_ms"] for r in per_query]
    ms_abl = [r["ablation_ms"] for r in per_query]

    t_p5, p_p5 = paired_t([a - b for a, b in zip(p5_prop, p5_abl)])
    t_nd, p_nd = paired_t([a - b for a, b in zip(nd_prop, nd_abl)])
    wins = sum(1 for a, b in zip(nd_prop, nd_abl) if a > b)
    ties = sum(1 for a, b in zip(nd_prop, nd_abl) if a == b)

    results = {
        "model": model_name,
        "n_queries": len(queries),
        "metrics": {
            "P@5": {"proposed": round(mean(p5_prop), 3), "text_only": round(mean(p5_abl), 3), "t": round(t_p5, 2), "p": p_p5},
            "nDCG@10": {"proposed": round(mean(nd_prop), 3), "text_only": round(mean(nd_abl), 3), "t": round(t_nd, 2), "p": p_nd},
            "mean_time_ms": {"proposed": round(mean(ms_prop), 1), "text_only": round(mean(ms_abl), 1)},
        },
        "mean_encode_ms": round(mean(encode_ms_all), 1),
        "latency_note": "Mean time is warm RANKING time only (query embedding excluded, "
                        "measured on the benchmark machine, not the deployed server). "
                        "The paper's ~209 ms / ~199 ms figures are the comparable "
                        "warm-ranking measurements from the serving instance.",
        "nDCG_wins_ties_losses": [wins, ties, len(queries) - wins - ties],
        "per_query": per_query,
    }
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n" + "=" * 64)
    print("PASTE-READY TABLE II (label-based retrieval comparison)")
    print("=" * 64)
    print(f"{'System':<22}{'P@5':>8}{'nDCG@10':>10}{'Mean time':>12}")
    print("-" * 64)
    print(f"{'Proposed (full rules)':<22}{mean(p5_prop):>8.2f}{mean(nd_prop):>10.2f}{mean(ms_prop):>9.0f} ms")
    print(f"{'Text-only ablation':<22}{mean(p5_abl):>8.2f}{mean(nd_abl):>10.2f}{mean(ms_abl):>9.0f} ms")
    print("-" * 64)
    print(f"Latency = warm ranking only (query embedding excluded, measured locally; "
          f"~{mean(encode_ms_all):.0f} ms avg here) -> comparable to the paper's 209/199 ms serving figures.")
    print(f"nDCG@10 per query: proposed higher on {wins}, tied on {ties}, lower on {len(queries) - wins - ties}")
    ptxt = f", p = {p_p5:.3f}" if p_p5 is not None else " (install scipy for the p-value)"
    ntxt = f", p = {p_nd:.3f}" if p_nd is not None else ""
    print(f"Paired t-test (df={len(queries) - 1}): t = {t_p5:.2f} for P@5{ptxt}; t = {t_nd:.2f} for nDCG@10{ntxt}")
    print(f"\nFull results written to {RESULTS_PATH}")
    print("Query colour/category labels are proxy relevance judgements; see the")
    print("paper's limitations section before interpreting the comparison.")


if __name__ == "__main__":
    main()
