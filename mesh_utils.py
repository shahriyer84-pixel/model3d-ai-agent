"""Pure-Python 3D geometry primitives, transforms, validation, and exporters."""

from __future__ import annotations

import base64
import json
import math
import struct
from pathlib import Path
from typing import Iterable, List, Tuple

from .models import Face, MeshData, PrimitiveSpec, ValidationReport, Vec3


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(v: Vec3) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _normalize(v: Vec3) -> Vec3:
    length = _norm(v)
    if length < 1e-12:
        return (0.0, 1.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def make_box(sx: float = 1.0, sy: float = 1.0, sz: float = 1.0) -> MeshData:
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts: List[Vec3] = [
        (-hx, -hy, -hz),
        (hx, -hy, -hz),
        (hx, hy, -hz),
        (-hx, hy, -hz),
        (-hx, -hy, hz),
        (hx, -hy, hz),
        (hx, hy, hz),
        (-hx, hy, hz),
    ]
    faces: List[Face] = [
        (0, 2, 1), (0, 3, 2),  # back
        (4, 5, 6), (4, 6, 7),  # front
        (0, 1, 5), (0, 5, 4),  # bottom
        (2, 3, 7), (2, 7, 6),  # top
        (0, 4, 7), (0, 7, 3),  # left
        (1, 2, 6), (1, 6, 5),  # right
    ]
    return MeshData(vertices=verts, faces=faces, name="box")


def make_cylinder(radius: float = 0.5, height: float = 1.0, segments: int = 20) -> MeshData:
    segments = max(6, int(segments))
    hy = height * 0.5
    verts: List[Vec3] = []
    faces: List[Face] = []

    for i in range(segments):
        angle = (2.0 * math.pi * i) / segments
        x = radius * math.cos(angle)
        z = radius * math.sin(angle)
        verts.append((x, -hy, z))
    for i in range(segments):
        angle = (2.0 * math.pi * i) / segments
        x = radius * math.cos(angle)
        z = radius * math.sin(angle)
        verts.append((x, hy, z))

    bottom_center = len(verts)
    verts.append((0.0, -hy, 0.0))
    top_center = len(verts)
    verts.append((0.0, hy, 0.0))

    for i in range(segments):
        nxt = (i + 1) % segments
        b0, b1 = i, nxt
        t0, t1 = i + segments, nxt + segments
        faces.append((b0, t0, t1))
        faces.append((b0, t1, b1))
        faces.append((bottom_center, b0, b1))
        faces.append((top_center, t1, t0))

    return MeshData(vertices=verts, faces=faces, name="cylinder")


def make_cone(radius: float = 0.5, height: float = 1.0, segments: int = 20) -> MeshData:
    segments = max(6, int(segments))
    hy = height * 0.5
    verts: List[Vec3] = []
    faces: List[Face] = []

    for i in range(segments):
        angle = (2.0 * math.pi * i) / segments
        verts.append((radius * math.cos(angle), -hy, radius * math.sin(angle)))

    apex = len(verts)
    verts.append((0.0, hy, 0.0))
    base_center = len(verts)
    verts.append((0.0, -hy, 0.0))

    for i in range(segments):
        nxt = (i + 1) % segments
        faces.append((i, apex, nxt))
        faces.append((base_center, i, nxt))

    return MeshData(vertices=verts, faces=faces, name="cone")


def make_sphere(radius: float = 0.5, rings: int = 12, segments: int = 20) -> MeshData:
    rings = max(6, int(rings))
    segments = max(8, int(segments))
    verts: List[Vec3] = [(0.0, radius, 0.0)]  # north pole
    faces: List[Face] = []

    for r in range(1, rings):
        phi = math.pi * r / rings
        y = radius * math.cos(phi)
        ring_r = radius * math.sin(phi)
        for s in range(segments):
            theta = 2.0 * math.pi * s / segments
            verts.append((ring_r * math.cos(theta), y, ring_r * math.sin(theta)))

    south_pole = len(verts)
    verts.append((0.0, -radius, 0.0))

    for s in range(segments):
        nxt = (s + 1) % segments
        faces.append((0, 1 + nxt, 1 + s))

    for r in range(rings - 2):
        row0 = 1 + r * segments
        row1 = 1 + (r + 1) * segments
        for s in range(segments):
            nxt = (s + 1) % segments
            faces.append((row0 + s, row0 + nxt, row1 + s))
            faces.append((row0 + nxt, row1 + nxt, row1 + s))

    last_row = 1 + (rings - 2) * segments
    for s in range(segments):
        nxt = (s + 1) % segments
        faces.append((south_pole, last_row + s, last_row + nxt))

    return MeshData(vertices=verts, faces=faces, name="sphere")


def make_torus(
    major_radius: float = 0.5,
    minor_radius: float = 0.16,
    major_segments: int = 24,
    minor_segments: int = 12,
) -> MeshData:
    major_segments = max(8, int(major_segments))
    minor_segments = max(6, int(minor_segments))
    verts: List[Vec3] = []
    faces: List[Face] = []

    for i in range(major_segments):
        u = 2.0 * math.pi * i / major_segments
        cu, su = math.cos(u), math.sin(u)
        for j in range(minor_segments):
            v = 2.0 * math.pi * j / minor_segments
            cv, sv = math.cos(v), math.sin(v)
            r = major_radius + minor_radius * cv
            verts.append((r * cu, minor_radius * sv, r * su))

    for i in range(major_segments):
        ni = (i + 1) % major_segments
        for j in range(minor_segments):
            nj = (j + 1) % minor_segments
            a = i * minor_segments + j
            b = ni * minor_segments + j
            c = ni * minor_segments + nj
            d = i * minor_segments + nj
            faces.append((a, b, c))
            faces.append((a, c, d))

    return MeshData(vertices=verts, faces=faces, name="torus")


def _rotate_xyz(v: Vec3, rot_deg: Vec3) -> Vec3:
    rx, ry, rz = (math.radians(a) for a in rot_deg)
    x, y, z = v

    cx, sx = math.cos(rx), math.sin(rx)
    y, z = y * cx - z * sx, y * sx + z * cx

    cy, sy = math.cos(ry), math.sin(ry)
    x, z = x * cy + z * sy, -x * sy + z * cy

    cz, sz = math.cos(rz), math.sin(rz)
    x, y = x * cz - y * sz, x * sz + y * cz
    return (x, y, z)


def transform_mesh(
    mesh: MeshData,
    position: Vec3 = (0.0, 0.0, 0.0),
    rotation_deg: Vec3 = (0.0, 0.0, 0.0),
    scale: Vec3 = (1.0, 1.0, 1.0),
) -> MeshData:
    sx, sy, sz = scale
    px, py, pz = position
    new_verts: List[Vec3] = []
    for vx, vy, vz in mesh.vertices:
        rx, ry, rz = _rotate_xyz((vx * sx, vy * sy, vz * sz), rotation_deg)
        new_verts.append((rx + px, ry + py, rz + pz))
    return MeshData(vertices=new_verts, faces=list(mesh.faces), name=mesh.name)


def merge_meshes(meshes: Iterable[MeshData], name: str = "model") -> MeshData:
    verts: List[Vec3] = []
    faces: List[Face] = []
    offset = 0
    for mesh in meshes:
        verts.extend(mesh.vertices)
        faces.extend((a + offset, b + offset, c + offset) for a, b, c in mesh.faces)
        offset += len(mesh.vertices)
    return MeshData(vertices=verts, faces=faces, name=name)


def build_primitive(spec: PrimitiveSpec) -> MeshData:
    kind = spec.kind.lower().strip()
    params = spec.params
    if kind in ("cube", "box"):
        mesh = make_box(
            sx=float(params.get("sx", 1.0)),
            sy=float(params.get("sy", 1.0)),
            sz=float(params.get("sz", 1.0)),
        )
    elif kind == "cylinder":
        mesh = make_cylinder(
            radius=float(params.get("radius", 0.5)),
            height=float(params.get("height", 1.0)),
            segments=int(params.get("segments", 20)),
        )
    elif kind == "cone":
        mesh = make_cone(
            radius=float(params.get("radius", 0.5)),
            height=float(params.get("height", 1.0)),
            segments=int(params.get("segments", 20)),
        )
    elif kind == "sphere":
        mesh = make_sphere(
            radius=float(params.get("radius", 0.5)),
            rings=int(params.get("rings", 12)),
            segments=int(params.get("segments", 20)),
        )
    elif kind == "torus":
        mesh = make_torus(
            major_radius=float(params.get("major_radius", 0.5)),
            minor_radius=float(params.get("minor_radius", 0.16)),
            major_segments=int(params.get("major_segments", 24)),
            minor_segments=int(params.get("minor_segments", 12)),
        )
    else:
        raise ValueError(f"Unsupported primitive kind: {spec.kind!r}")

    mesh.name = spec.name
    return transform_mesh(
        mesh,
        position=spec.position,
        rotation_deg=spec.rotation_deg,
        scale=spec.scale,
    )


def compute_bounds(mesh: MeshData) -> Tuple[Vec3, Vec3]:
    if not mesh.vertices:
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    xs = [v[0] for v in mesh.vertices]
    ys = [v[1] for v in mesh.vertices]
    zs = [v[2] for v in mesh.vertices]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def validate_mesh(mesh: MeshData, min_triangles: int = 4) -> ValidationReport:
    issues: List[str] = []
    n_verts = len(mesh.vertices)
    out_of_bounds = 0
    degenerate = 0

    for a, b, c in mesh.faces:
        if a < 0 or b < 0 or c < 0 or a >= n_verts or b >= n_verts or c >= n_verts:
            out_of_bounds += 1
            continue
        va, vb, vc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        area2 = _norm(_cross(_sub(vb, va), _sub(vc, va)))
        if area2 < 1e-10:
            degenerate += 1

    bbox_min, bbox_max = compute_bounds(mesh)
    dims = (
        bbox_max[0] - bbox_min[0],
        bbox_max[1] - bbox_min[1],
        bbox_max[2] - bbox_min[2],
    )
    is_grounded = abs(bbox_min[1]) < 1e-3

    if n_verts == 0:
        issues.append("Mesh has zero vertices.")
    if len(mesh.faces) < min_triangles:
        issues.append(f"Mesh has fewer than {min_triangles} triangles.")
    if out_of_bounds:
        issues.append(f"{out_of_bounds} face(s) reference out-of-bounds vertex indices.")
    if degenerate:
        issues.append(f"{degenerate} degenerate (zero-area) triangle(s) detected.")
    if not is_grounded and n_verts > 0:
        issues.append(f"Mesh is not grounded at y=0 (min_y={bbox_min[1]:.4f}).")

    is_valid = (
        n_verts > 0
        and len(mesh.faces) >= min_triangles
        and out_of_bounds == 0
        and degenerate == 0
        and is_grounded
    )
    return ValidationReport(
        is_valid=is_valid,
        vertex_count=n_verts,
        face_count=len(mesh.faces),
        degenerate_faces=degenerate,
        out_of_bounds_indices=out_of_bounds,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        dimensions=dims,
        is_grounded=is_grounded,
        issues=issues,
    )


def repair_mesh(mesh: MeshData, target_height: float | None = None) -> MeshData:
    """Remove invalid/degenerate faces, center X/Z, ground at y=0, and scale height."""
    n_verts = len(mesh.vertices)
    clean_faces: List[Face] = []
    for a, b, c in mesh.faces:
        if a < 0 or b < 0 or c < 0 or a >= n_verts or b >= n_verts or c >= n_verts:
            continue
        va, vb, vc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        if _norm(_cross(_sub(vb, va), _sub(vc, va))) >= 1e-10:
            clean_faces.append((a, b, c))

    repaired = MeshData(vertices=list(mesh.vertices), faces=clean_faces, name=mesh.name)
    if not repaired.vertices:
        return repaired

    bmin, bmax = compute_bounds(repaired)
    cx = (bmin[0] + bmax[0]) * 0.5
    cz = (bmin[2] + bmax[2]) * 0.5
    height = bmax[1] - bmin[1]
    scale = (target_height / height) if (target_height and height > 1e-6) else 1.0

    new_verts: List[Vec3] = []
    for vx, vy, vz in repaired.vertices:
        new_verts.append(
            (
                (vx - cx) * scale,
                (vy - bmin[1]) * scale,
                (vz - cz) * scale,
            )
        )
    return MeshData(vertices=new_verts, faces=clean_faces, name=repaired.name)


def compute_vertex_normals(mesh: MeshData) -> List[Vec3]:
    """Compute area-weighted smooth vertex normals."""
    accum = [[0.0, 0.0, 0.0] for _ in mesh.vertices]
    n_verts = len(mesh.vertices)
    for a, b, c in mesh.faces:
        if a >= n_verts or b >= n_verts or c >= n_verts:
            continue
        va, vb, vc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        nx, ny, nz = _cross(_sub(vb, va), _sub(vc, va))
        for idx in (a, b, c):
            accum[idx][0] += nx
            accum[idx][1] += ny
            accum[idx][2] += nz
    return [_normalize((v[0], v[1], v[2])) for v in accum]


def _build_gltf_payload(mesh: MeshData) -> Tuple[dict, bytes]:
    """Build a glTF 2.0 JSON document and tightly packed little-endian binary buffer."""
    normals = compute_vertex_normals(mesh)
    pos_bytes = b"".join(struct.pack("<3f", *v) for v in mesh.vertices)
    norm_bytes = b"".join(struct.pack("<3f", *n) for n in normals)

    use_u32 = len(mesh.vertices) > 65535
    idx_fmt = "<I" if use_u32 else "<H"
    component_type = 5125 if use_u32 else 5123  # UNSIGNED_INT or UNSIGNED_SHORT
    idx_bytes = b"".join(struct.pack(idx_fmt, idx) for face in mesh.faces for idx in face)

    def _pad4(data: bytes) -> bytes:
        rem = len(data) % 4
        return data + (b"\x00" * (4 - rem) if rem else b"")

    pos_offset = 0
    pos_padded = _pad4(pos_bytes)
    norm_offset = len(pos_padded)
    norm_padded = _pad4(norm_bytes)
    idx_offset = norm_offset + len(norm_padded)
    idx_padded = _pad4(idx_bytes)
    bin_data = pos_padded + norm_padded + idx_padded

    bmin, bmax = compute_bounds(mesh)
    gltf = {
        "asset": {"version": "2.0", "generator": "model3d-ai-agent"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": mesh.name}],
        "meshes": [
            {
                "name": mesh.name,
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1},
                        "indices": 2,
                        "mode": 4,  # TRIANGLES
                    }
                ],
            }
        ],
        "buffers": [{"byteLength": len(bin_data)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": pos_offset, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": norm_offset, "byteLength": len(norm_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": idx_offset, "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,  # FLOAT
                "count": len(mesh.vertices),
                "type": "VEC3",
                "min": [round(x, 6) for x in bmin],
                "max": [round(x, 6) for x in bmax],
            },
            {
                "bufferView": 1,
                "componentType": 5126,  # FLOAT
                "count": len(normals),
                "type": "VEC3",
            },
            {
                "bufferView": 2,
                "componentType": component_type,
                "count": len(mesh.faces) * 3,
                "type": "SCALAR",
            },
        ],
    }
    return gltf, bin_data


def export_obj(mesh: MeshData, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Generated by model3d-ai-agent", f"o {mesh.name}"]
    for vx, vy, vz in mesh.vertices:
        lines.append(f"v {vx:.6f} {vy:.6f} {vz:.6f}")
    for a, b, c in mesh.faces:
        lines.append(f"f {a + 1} {b + 1} {c + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_stl_ascii(mesh: MeshData, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"solid {mesh.name}"]
    for a, b, c in mesh.faces:
        va, vb, vc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
        normal = _normalize(_cross(_sub(vb, va), _sub(vc, va)))
        lines.append(f"  facet normal {normal[0]:.6f} {normal[1]:.6f} {normal[2]:.6f}")
        lines.append("    outer loop")
        lines.append(f"      vertex {va[0]:.6f} {va[1]:.6f} {va[2]:.6f}")
        lines.append(f"      vertex {vb[0]:.6f} {vb[1]:.6f} {vb[2]:.6f}")
        lines.append(f"      vertex {vc[0]:.6f} {vc[1]:.6f} {vc[2]:.6f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append(f"endsolid {mesh.name}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def export_gltf(mesh: MeshData, path: Path) -> Path:
    """Export a self-contained glTF 2.0 (.gltf) file with embedded base64 buffer."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gltf, bin_data = _build_gltf_payload(mesh)
    b64 = base64.b64encode(bin_data).decode("ascii")
    gltf["buffers"][0]["uri"] = f"data:application/octet-stream;base64,{b64}"
    path.write_text(json.dumps(gltf, indent=2) + "\n", encoding="utf-8")
    return path


def export_glb(mesh: MeshData, path: Path) -> Path:
    """Export a binary glTF 2.0 (.glb) file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    gltf, bin_data = _build_gltf_payload(mesh)

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_bytes += b" " * json_pad

    bin_pad = (4 - (len(bin_data) % 4)) % 4
    bin_bytes = bin_data + (b"\x00" * bin_pad)

    total_length = 12 + 8 + len(json_bytes) + 8 + len(bin_bytes)
    header = struct.pack("<4sII", b"glTF", 2, total_length)
    json_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes  # "JSON"
    bin_chunk = struct.pack("<II", len(bin_bytes), 0x004E4942) + bin_bytes  # "BIN\x00"

    path.write_bytes(header + json_chunk + bin_chunk)
    return path
