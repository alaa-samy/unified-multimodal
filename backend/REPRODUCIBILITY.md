# Reproducibility & System Status

This document separates **what the camera-ready paper reports** from **what this
repository provides by default**, so neither is overstated.

## Encoder: paper model vs. repository default

| | Model | Dimension | Role |
|---|---|---|---|
| **Paper (reported results, Table II)** | OpenAI **CLIP ViT-L/14** (`openai/clip-vit-large-patch14`) | 768 | The experimental system the paper's numbers describe |
| **Repository default** | **SigLIP** (`google/siglip-base-patch16-224`) | 768 | The currently recommended default; **not** the paper's reported model |
| Paper's baseline switch | `EMBEDDING_MODEL=clip` → CLIP ViT-L/14 | 768 | Reproduces the paper configuration |

To reproduce the paper's retrieval comparison:

```bash
cd backend
EMBEDDING_MODEL=clip python scripts/benchmark_retrieval.py
```

The script implements the paper's protocol exactly: 30 fixed "colour + category"
text queries (label groups with >= 3 products; the set is stored in
`backend/evaluation/queries_30.json`), the deployed ranking rules vs. a
text-only ablation, Precision@5, nDCG@10 (binary label-based relevance),
mean per-query latency, and a paired t-test (29 df). Results are written to
`backend/evaluation/benchmark_results.json`.

Because the two encoders produce different embedding spaces, **SigLIP results
are not comparable to the paper's CLIP results**. The serving code validates
the model identity recorded in `index_metadata.json` and refuses to serve an
index built with a different encoder.

## Data acquisition (Pix3D)

Large artifacts are intentionally not committed. To reconstruct the catalog:

1. Download Pix3D (`pix3d.zip`, the 10,069-image release) from
   <http://pix3d.csail.mit.edu/> and unpack so that `data/pix3d/pix3d.json`
   and `data/pix3d/model/...`, `data/pix3d/img/...` exist.
2. Build the catalog, indexes and GLB assets:

   ```bash
   cd backend
   python preprocess_pix3d.py        # clean_products.json + FAISS indexes + id_map
   python recompute_metadata.py      # color histograms for all products
   python scripts/convert_pix3d_to_glb.py   # Blender/bpy, OBJ -> GLB (optional, for 3D/AR)
   ```

3. Expected outputs (measured on the paper's Pix3D snapshot):
   **10,069 products**; 390 OBJ->GLB conversions; image index = image matrix
   used for serving; text index is evaluation-only. See
   `backend/scripts/measure_model_stats.py` for the conversion statistics
   (Table 2 of the thesis).

## Canonical backend

`backend/main.py` is the **deployed** backend (see `vercel.json`). The
alternate `backend/server.py` (clean-architecture layout) is an experimental
parallel implementation and is **not** the deployed path.

## Feature status honesty

- **Multi-image search**: backend averages multiple uploaded image embeddings;
  the frontend submits every selected image.
- **Voice**: client-side WAV encoding + local Whisper (`base.en` default,
  English only). Domain-rejection uses a furniture vocabulary check.
- **VLM (LLaVA/CogVLM)**: optional extension, disabled by default
  (`VLM_PROVIDER` empty); the default pipeline is frozen-embedding retrieval.
- **LLM query rewriting**: optional (OpenAI-compatible endpoint or local
  Ollama); falls back to deterministic cleanup when unavailable.
- **AR / 3D**: `model-viewer` 3D preview everywhere; WebXR/Scene Viewer room
  placement on supporting Android browsers; **iOS room placement is not
  available** (catalog serves GLB, Quick Look needs USDZ).
- **Checkout**: simulated. The cart syncs to the backend and orders are placed
  through the backend's in-memory order route; **no real payment** is
  processed and no card data is transmitted.
- **Evaluation dashboard**: collects real local sessions/surveys; on first
  open it seeds **synthetic demo data** (clearly badged) which must never be
  reported as participant results. SUS and controlled-comparison studies were
  designed and instrumented but **not completed** at the time of the paper.
