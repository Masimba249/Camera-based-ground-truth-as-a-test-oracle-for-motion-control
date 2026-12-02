"""Convert a coloured STEP assembly to one OBJ + MTL, grouped by colour.

usage: cad_to_obj.py model.step out_dir [linear_deflection_mm] [angular_rad] [min_part_mm]

Step 1 of 2 for the Gazebo model of the UGV Beast; obj_to_glb.py is step 2.
The shipped ros2_ws/.../models/ugv_beast/ugv_beast.glb was made with

    cad_to_obj.py "UGV Files/.../UGV Beast PT ROS2 Kit.step" out 0.4 0.5 8
    obj_to_glb.py out/model.obj out/model.mtl ugv_beast.glb

Needs cadquery-ocp (pip install cadquery-ocp), which pulls in a large VTK.

Units stay millimetres (scale in the SDF). Triangles are grouped by the
nearest assigned colour (face colour, else part colour, else parent colour).
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.Quantity import Quantity_Color
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_Label, TDF_LabelSequence
from OCP.TDocStd import TDocStd_Document
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.XCAFDoc import XCAFDoc_ColorTool, XCAFDoc_ColorType, XCAFDoc_DocumentTool

GEN, SURF = XCAFDoc_ColorType.XCAFDoc_ColorGen, XCAFDoc_ColorType.XCAFDoc_ColorSurf
DEFAULT = (0.55, 0.55, 0.58)


def main():
    path, out_dir = sys.argv[1], Path(sys.argv[2])
    lin = float(sys.argv[3]) if len(sys.argv) > 3 else 0.4
    ang = float(sys.argv[4]) if len(sys.argv) > 4 else 0.5
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    doc = TDocStd_Document(TCollection_ExtendedString("doc"))
    r = STEPCAFControl_Reader()
    r.SetColorMode(True)
    r.SetNameMode(True)
    r.ReadFile(path)
    r.Transfer(doc)
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    ct = XCAFDoc_DocumentTool.ColorTool_s(doc.Main())
    print(f"read {time.time() - t0:.0f} s", flush=True)

    def color_of(label):
        c = Quantity_Color()
        for kind in (SURF, GEN):
            if XCAFDoc_ColorTool.GetColor_s(label, kind, c):
                return (c.Red(), c.Green(), c.Blue())
        return None

    def shape_color(shape):
        c = Quantity_Color()
        for kind in (SURF, GEN):
            if ct.GetColor(shape, kind, c):
                return (c.Red(), c.Green(), c.Blue())
        return None

    groups = defaultdict(lambda: ([], []))      # colour -> (verts, faces)
    leaves = []

    def walk(label, loc, inherited):
        target = label
        if st.IsReference_s(label):
            ref = TDF_Label()
            st.GetReferredShape_s(label, ref)
            target = ref
        col = color_of(label) or color_of(target) or inherited
        shape = st.GetShape_s(label)
        if st.IsAssembly_s(target):
            kids = TDF_LabelSequence()
            st.GetComponents_s(target, kids, False)
            child_loc = loc.Multiplied(shape.Location())
            for i in range(1, kids.Length() + 1):
                walk(kids.Value(i), child_loc, col)
        else:
            leaves.append((shape.Moved(loc), col))

    roots = TDF_LabelSequence()
    st.GetFreeShapes(roots)
    for i in range(1, roots.Length() + 1):
        walk(roots.Value(i), TopLoc_Location(), None)
    print(f"{len(leaves)} parts", flush=True)

    min_size = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0
    from OCP.BRepBndLib import BRepBndLib
    from OCP.Bnd import Bnd_Box
    skipped = 0
    ntri = 0
    for k, (shape, col) in enumerate(leaves):
        if min_size > 0:
            b = Bnd_Box()
            BRepBndLib.Add_s(shape, b, True)
            if b.IsVoid():
                continue
            x0, y0, z0, x1, y1, z1 = b.Get()
            if max(x1 - x0, y1 - y0, z1 - z0) < min_size:
                skipped += 1
                continue
        BRepMesh_IncrementalMesh(shape, lin, False, ang, True)
        exp = TopExp_Explorer(shape, TopAbs_FACE)
        while exp.More():
            face = TopoDS.Face_s(exp.Current())
            exp.Next()
            fc = shape_color(face) or col or DEFAULT
            key = tuple(round(v, 2) for v in fc)
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation_s(face, loc)
            if tri is None:
                continue
            trsf = loc.Transformation()
            verts, faces = groups[key]
            base = len(verts)
            for i in range(1, tri.NbNodes() + 1):
                p = tri.Node(i).Transformed(trsf)
                verts.append((p.X(), p.Y(), p.Z()))
            rev = face.Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                if rev:
                    b, c = c, b
                faces.append((base + a, base + b, base + c))
            ntri += tri.NbTriangles()
        if k % 200 == 0:
            print(f"  {k}/{len(leaves)} parts, {ntri} triangles", flush=True)

    mtl = out_dir / "model.mtl"
    obj = out_dir / "model.obj"
    with mtl.open("w") as m:
        for i, key in enumerate(groups):
            m.write(f"newmtl c{i}\nKd {key[0]:.3f} {key[1]:.3f} {key[2]:.3f}\n"
                    f"Ka {key[0]:.3f} {key[1]:.3f} {key[2]:.3f}\n"
                    "Ks 0.1 0.1 0.1\nNs 20\nd 1\n\n")
    with obj.open("w") as o:
        o.write("# generated from STEP by cad_to_obj.py, units mm\nmtllib model.mtl\n")
        offset = 0
        for i, (key, (verts, faces)) in enumerate(groups.items()):
            o.write(f"o part_c{i}\nusemtl c{i}\n")
            o.write("".join(f"v {x:.3f} {y:.3f} {z:.3f}\n" for x, y, z in verts))
            o.write("".join(f"f {a + offset} {b + offset} {c + offset}\n"
                            for a, b, c in faces))
            offset += len(verts)
    print(f"skipped {skipped} parts smaller than {min_size} mm")
    print(f"done: {ntri} triangles in {len(groups)} colours, {time.time() - t0:.0f} s")
    for key, (v, f) in sorted(groups.items(), key=lambda kv: -len(kv[1][1]))[:12]:
        print(f"  colour {key}: {len(f)} triangles")


if __name__ == "__main__":
    main()
