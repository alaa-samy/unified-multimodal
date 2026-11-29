"""
Measure REAL OBJ vs GLB 3D-model statistics for thesis Table 2.

Run from the backend folder (where data/pix3d lives):
    python scripts/measure_model_stats.py

Requires: trimesh (pip install trimesh) - sizes are measured without it,
vertex/face counts need it.

Outputs a paste-ready Table 2 with honest before/after numbers computed
from YOUR actual data. Nothing here is estimated.

Pix3D layout expected (matches scripts/batch_convert.py + preprocess_pix3d.py):
    data/pix3d/model/<category>/<model_id>/model.obj   (OBJ file is named model.obj)
    data/pix3d/glb/<category>/<model_id>.glb           (GLB is named by the parent folder)
"""
import sys
from pathlib import Path

ROOT = Path("data/pix3d")
OBJ_ROOT = ROOT / "model"
GLB_ROOT = ROOT / "glb"

if not OBJ_ROOT.exists():
    sys.exit("data/pix3d/model not found - run from the backend folder")
if not GLB_ROOT.exists():
    sys.exit("data/pix3d/glb not found - run from the backend folder")

# GLB files are named <model_id>.glb (model_id = the OBJ's parent folder name),
# so index them by stem = model_id.
glb_by_id = {p.stem: p for p in GLB_ROOT.rglob("*.glb")}
print(f"Found {len(glb_by_id)} GLB files")

obj_files = sorted(OBJ_ROOT.rglob("*.obj"))
print(f"Found {len(obj_files)} OBJ files")
for o in obj_files[:3]:
    print(f"  sample OBJ: {o}")
if not obj_files:
    sys.exit("No OBJ files under data/pix3d/model - check the folder layout")

try:
    import trimesh
    HAVE_TRIMESH = True
except ImportError:
    HAVE_TRIMESH = False
    print("trimesh not installed - vertex/face counts will be skipped")

rows = []
obj_sizes, glb_sizes = [], []
obj_verts, glb_verts, obj_faces, glb_faces = [], [], [], []
matched = 0
unmatched_samples = []

for obj in obj_files:
    # OBJ lives at model/<category>/<model_id>/model.obj -> id is the parent folder
    model_id = obj.parent.name
    category = obj.parent.parent.name
    # Prefer the exact category path (numeric ids like 0001 repeat across
    # categories); fall back to a global id lookup only if that misses.
    glb = GLB_ROOT / category / f"{model_id}.glb"
    if not glb.exists():
        glb = glb_by_id.get(model_id)
    if glb is None and len(unmatched_samples) < 3:
        unmatched_samples.append(f"{obj} (expected glb/{category}/{model_id}.glb)")
    if glb is None or not glb.exists():
        continue
    matched += 1
    o_size = obj.stat().st_size
    g_size = glb.stat().st_size
    obj_sizes.append(o_size)
    glb_sizes.append(g_size)
    row = {"obj": obj, "o_mb": o_size / 1e6, "g_mb": g_size / 1e6}
    if HAVE_TRIMESH:
        try:
            m = trimesh.load(str(obj), force="mesh", process=False)
            row["ov"], row["of"] = len(m.vertices), len(m.faces)
            obj_verts.append(row["ov"]); obj_faces.append(row["of"])
        except Exception:
            row["ov"] = row["of"] = None
        try:
            g = trimesh.load(str(glb), force="mesh", process=False)
            row["gv"], row["gf"] = len(g.vertices), len(g.faces)
            glb_verts.append(row["gv"]); glb_faces.append(row["gf"])
        except Exception:
            row["gv"] = row["gf"] = None
    rows.append(row)

if not rows:
    print("\nNo OBJ matched any GLB. Expected GLB path for first OBJs:")
    for s in unmatched_samples:
        print(f"  {s}")
    sys.exit("Check that data/pix3d/glb/<category>/<model_id>.glb exists for converted models")

def avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")

o_mb, g_mb = avg(obj_sizes), avg(glb_sizes)
size_red = (1 - g_mb / o_mb) * 100

print(f"\nMatched {matched} OBJ/GLB pairs "
      f"({matched}/{len(obj_files)} OBJs have a converted GLB)\n")
print("=" * 62)
print("PASTE-READY TABLE 2 (numbers computed from your actual files)")
print("=" * 62)
print(f"""
Metric                        Before (OBJ)    After (GLB)     Change
---------------------------------------------------------------------
Average file size             {o_mb:8.2f} MB    {g_mb:8.2f} MB    {size_red:5.1f}% smaller
Total storage                 {sum(obj_sizes)/1e9:8.2f} GB    {sum(glb_sizes)/1e9:8.2f} GB    {(1 - sum(glb_sizes)/sum(obj_sizes))*100:5.1f}% smaller""")
if HAVE_TRIMESH and obj_verts:
    ov, gv = avg(obj_verts), avg(glb_verts)
    of_, gf_ = avg(obj_faces), avg(glb_faces)
    print(f"Average vertex count         {ov:12,.0f}    {gv:12,.0f}    {(1 - gv/ov)*100:5.1f}% fewer")
    print(f"Average face count           {of_:12,.0f}    {gf_:12,.0f}    {(1 - gf_/of_)*100:5.1f}% fewer")
print("""
---------------------------------------------------------------------
Notes:
- GLB models carry a single base material color derived from the product
  photograph (no texture maps), so the texture-resolution row of the
  original draft table does not apply.
- If GLB files are LARGER than the OBJs, frame the conversion as
  'web/AR-ready format' (renders in <model-viewer>) rather than
  'compression' - both numbers are honest.
""")
sample = rows[0]
print(f"Example pair: {sample['obj']} -> {sample['obj'].parent.name}.glb")
