"""Convert cad_to_obj.py output (OBJ + MTL, mm, Z up) to one binary glTF (.glb).

usage: obj_to_glb.py in.obj in.mtl out.glb

* metres, so the SDF needs no <scale>;
* Z-up as in the CAD model, which is how Gazebo's glTF loader reads it
  (other glTF viewers will show it lying on its back);
* one primitive per CAD colour, as a PBR material (metallic 0, rough 0.75);
* smooth per-vertex normals (each CAD face has its own vertices, so edges
  between faces stay sharp).
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

src, mtl, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])

colors, cur = {}, None
for line in mtl.read_text().splitlines():
    if line.startswith("newmtl "):
        cur = line.split()[1]
    elif line.startswith("Kd ") and cur:
        colors[cur] = [float(v) for v in line.split()[1:4]]

verts, groups = [], []                       # groups: [material, faces]
for line in src.read_text().splitlines():
    if line.startswith("v "):
        verts.append([float(t) for t in line.split()[1:4]])
    elif line.startswith("usemtl "):
        groups.append([line.split()[1], []])
    elif line.startswith("f "):
        groups[-1][1].append([int(t) - 1 for t in line.split()[1:4]])

V_all = np.asarray(verts, dtype=np.float64) / 1000.0          # mm -> m
bin_chunks, buffer_views, accessors, meshes_prims, materials = [], [], [], [], []
offset = 0


def add_view(data: bytes, target: int) -> int:
    global offset
    pad = (-len(data)) % 4
    bin_chunks.append(data + b"\0" * pad)
    buffer_views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data),
                         "target": target})
    offset += len(data) + pad
    return len(buffer_views) - 1


for gi, (mat, faces) in enumerate(groups):
    F = np.asarray(faces, dtype=np.int64)
    used, inv = np.unique(F.ravel(), return_inverse=True)
    V = V_all[used]
    idx = inv.reshape(-1, 3).astype(np.uint32)
    a, b, c = V[idx[:, 0]], V[idx[:, 1]], V[idx[:, 2]]
    fn = np.cross(b - a, c - a)
    N = np.zeros_like(V)
    for k in range(3):
        np.add.at(N, idx[:, k], fn)
    n = np.linalg.norm(N, axis=1, keepdims=True)
    N = np.where(n > 0, N / np.maximum(n, 1e-15), [0.0, 0.0, 1.0])
    # Gazebo (gz-common 5 / assimp) reads .glb as Z-up with no Y-up
    # conversion - verified by rendering - so vertices are stored as-is.
    Vy = V.astype(np.float32)
    Ny = N.astype(np.float32)
    pv = add_view(Vy.tobytes(), 34962)
    nv = add_view(Ny.tobytes(), 34962)
    iv = add_view(idx.ravel().tobytes(), 34963)
    accessors += [
        {"bufferView": pv, "componentType": 5126, "count": len(Vy), "type": "VEC3",
         "min": Vy.min(axis=0).tolist(), "max": Vy.max(axis=0).tolist()},
        {"bufferView": nv, "componentType": 5126, "count": len(Ny), "type": "VEC3"},
        {"bufferView": iv, "componentType": 5125, "count": int(idx.size), "type": "SCALAR"},
    ]
    rgb = colors.get(mat, [0.55, 0.55, 0.58])
    materials.append({"name": mat, "pbrMetallicRoughness": {
        "baseColorFactor": rgb + [1.0], "metallicFactor": 0.0, "roughnessFactor": 0.75}})
    base = len(accessors) - 3
    meshes_prims.append({"attributes": {"POSITION": base, "NORMAL": base + 1},
                         "indices": base + 2, "material": gi})

binary = b"".join(bin_chunks)
gltf = {
    "asset": {"version": "2.0", "generator": "motion_oracle obj_to_glb.py"},
    "scene": 0, "scenes": [{"nodes": [0]}],
    "nodes": [{"name": "ugv_beast", "mesh": 0}],
    "meshes": [{"name": "ugv_beast", "primitives": meshes_prims}],
    "materials": materials, "accessors": accessors, "bufferViews": buffer_views,
    "buffers": [{"byteLength": len(binary)}],
}
js = json.dumps(gltf, separators=(",", ":")).encode()
js += b" " * ((-len(js)) % 4)
with dst.open("wb") as f:
    f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(binary)))
    f.write(struct.pack("<I4s", len(js), b"JSON") + js)
    f.write(struct.pack("<I4s", len(binary), b"BIN\0") + binary)
tris = sum(len(f) for _, f in groups)
print(f"{dst}: {tris} triangles, {len(groups)} materials, {dst.stat().st_size / 1e6:.1f} MB")
