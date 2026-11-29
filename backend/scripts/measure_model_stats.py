"""
Measure REAL OBJ vs GLB 3D-model statistics for thesis Table 2.

Run from the backend folder (where data/pix3d lives):
    python scripts/measure_model_stats.py

Requires: trimesh (pip install trimesh) - sizes are measured without it,
vertex/face counts need it.

Outputs a paste-ready Table 2 with honest before/after numbers computed
from YOUR actual data. Nothing here is estimated.
"""
import os
import sys
from pathlib import Path

ROOT = Path("data/pix3d")
OBJ_ROOT = ROOT / "model"
GLB_ROOT = ROOT / "glb"

if not OBJ_ROOT.exists():
    sys.exit("data/pix3d/model not found - run from the backend folder")

# Map every GLB by stem so OBJ files can be matched regardless of layout
glb_by_stem = {p.stem: p for p in GLB_ROOT.rglob("*.glb")}
print(f"Found {len(glb_by_stem)} GLB files")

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

for obj in sorted(OBJ_ROOT.rglob("*.obj")):
    glb = glb_by_stem.get(obj.stem)
    if glb is None:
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
    sys.exit("No OBJ files matched to GLB files - check folder layout")

def avg(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")

o_mb, g_mb = avg(obj_sizes), avg(glb_sizes)
size_red = (1 - g_mb / o_mb) * 100

print(f"\nMatched {matched} OBJ/GLB pairs\n")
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
Note: GLB models carry a single base material color derived from the
product photograph (no texture maps), which is why the texture-resolution
row of the original draft table does not apply.
""")
sample = rows[0]
print(f"Example pair: {sample['obj'].name} -> {sample['obj'].stem}.glb")
