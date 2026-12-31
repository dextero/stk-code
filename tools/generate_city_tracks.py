#!/usr/bin/env python3
"""
Procedural SuperTuxKart track generator for real-world Polish cities:
  - Dąbrowa Górnicza (Pogoria III lakefront & Pałac Kultury Zagłębia / Centrum)
  - Kraków (Rynek Główny, Sukiennice, Kościół Mariacki, Planty, Wawel & Wisła)
  - Warszawa (PKiN, Śródmieście skyscrapers, Plac Zamkowy, Wisłostrada & bridge)

Generates complete, playable STK track folders containing:
  - track.xml, scene.xml, quads.xml, graph.xml, materials.xml
  - track.spm (static SPMN v1 binary mesh with road, curbs, walls, terrain,
    water, start gantry, buildings, trees, and iconic city landmarks)
  - Procedural PNG textures and a stylized map preview screenshot.png

Requires:
    pip install pillow

Usage:
    python3 tools/generate_city_tracks.py
    python3 tools/generate_city_tracks.py --output-dir data/tracks
"""

import argparse
import math
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    print("Error: Pillow is required. Install with: pip install pillow", file=sys.stderr)
    sys.exit(1)

Vec3 = Tuple[float, float, float]
Vec2 = Tuple[float, float]
Color3 = Tuple[int, int, int]


# ---------------------------------------------------------------------------
# Vector math helpers
# ---------------------------------------------------------------------------

def v_add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_scale(a: Vec3, s: float) -> Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_len(a: Vec3) -> float:
    return math.sqrt(v_dot(a, a))


def v_norm(a: Vec3) -> Vec3:
    l = v_len(a)
    if l < 1e-8:
        return (0.0, 1.0, 0.0)
    return (a[0] / l, a[1] / l, a[2] / l)


def catmull_rom_closed(points: Sequence[Vec3], samples_per_seg: int) -> List[Vec3]:
    """Sample a closed centripetal-like Catmull-Rom spline."""
    n = len(points)
    out: List[Vec3] = []
    for i in range(n):
        p0 = points[(i - 1) % n]
        p1 = points[i]
        p2 = points[(i + 1) % n]
        p3 = points[(i + 2) % n]
        for s in range(samples_per_seg):
            t = s / float(samples_per_seg)
            t2 = t * t
            t3 = t2 * t
            res = []
            for c in range(3):
                val = 0.5 * (
                    (2.0 * p1[c])
                    + (-p0[c] + p2[c]) * t
                    + (2.0 * p0[c] - 5.0 * p1[c] + 4.0 * p2[c] - p3[c]) * t2
                    + (-p0[c] + 3.0 * p1[c] - 3.0 * p2[c] + p3[c]) * t3
                )
                res.append(val)
            out.append((res[0], res[1], res[2]))
    return out


# ---------------------------------------------------------------------------
# Binary SPM (SPMN v1) exporter matching src/graphics/sp_mesh_loader.cpp
# ---------------------------------------------------------------------------

def pack_2_10_10_10_rev(vec: Vec3) -> bytes:
    """Pack a unit normal into GL_INT_2_10_10_10_REV matching export_spm.py."""
    ret = 0
    for idx, comp in enumerate(vec):
        v = max(-1.0, min(1.0, comp))
        if v > 0.0:
            part = int(v * 511.0 + 0.5)
        else:
            part = int(v * 512.0 - 0.5)
        ret |= (part & 1023) << (idx * 10)
    return struct.pack("<I", ret)


class SPMMeshBuilder:
    """Builds a static SPMN v1 mesh grouped by material texture name."""

    def __init__(self) -> None:
        # material_tex -> list of (pos, normal, uv, color) triangles (3 tuples each)
        self.materials: Dict[str, List[Tuple[Tuple[Vec3, Vec3, Vec2, Color3], ...]]] = {}

    def add_triangle(
        self,
        tex: str,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        uv0: Vec2,
        uv1: Vec2,
        uv2: Vec2,
        normal: Optional[Vec3] = None,
        color: Color3 = (255, 255, 255),
    ) -> None:
        e1 = v_sub(p1, p0)
        e2 = v_sub(p2, p0)
        calc_n = v_cross(e1, e2)
        if v_len(calc_n) < 1e-8:
            return
        calc_n = v_norm(calc_n)
        if normal is None:
            n = calc_n
        else:
            n = v_norm(normal)
            # Enforce outward winding matching STK's SPM coordinate convention
            if v_dot(calc_n, n) < 0.0:
                p1, p2 = p2, p1
                uv1, uv2 = uv2, uv1
        self.materials.setdefault(tex, []).append(
            ((p0, n, uv0, color), (p1, n, uv1, color), (p2, n, uv2, color))
        )

    def add_quad(
        self,
        tex: str,
        p0: Vec3,
        p1: Vec3,
        p2: Vec3,
        p3: Vec3,
        uv0: Vec2,
        uv1: Vec2,
        uv2: Vec2,
        uv3: Vec2,
        normal: Optional[Vec3] = None,
        color: Color3 = (255, 255, 255),
    ) -> None:
        """Add a quad (p0, p1, p2, p3) split into two triangles."""
        self.add_triangle(tex, p0, p1, p2, uv0, uv1, uv2, normal, color)
        self.add_triangle(tex, p0, p2, p3, uv0, uv2, uv3, normal, color)

    def add_box(
        self,
        tex_sides: str,
        tex_top: str,
        cx: float,
        base_y: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        yaw_rad: float = 0.0,
        uv_tile_x: float = 1.0,
        uv_tile_y: float = 1.0,
        color: Color3 = (255, 255, 255),
        top_color: Optional[Color3] = None,
    ) -> None:
        """Add a yaw-rotated architectural box resting on base_y."""
        hx, hz = sx * 0.5, sz * 0.5
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)

        def pt(lx: float, ly: float, lz: float) -> Vec3:
            rx = lx * c - lz * s
            rz = lx * s + lz * c
            return (cx + rx, base_y + ly, cz + rz)

        def nrm(lx: float, ly: float, lz: float) -> Vec3:
            rx = lx * c - lz * s
            rz = lx * s + lz * c
            return v_norm((rx, ly, rz))

        # 8 corners: bottom (b0..b3), top (t0..t3)
        b0 = pt(-hx, 0, -hz)
        b1 = pt(hx, 0, -hz)
        b2 = pt(hx, 0, hz)
        b3 = pt(-hx, 0, hz)
        t0 = pt(-hx, sy, -hz)
        t1 = pt(hx, sy, -hz)
        t2 = pt(hx, sy, hz)
        t3 = pt(-hx, sy, hz)

        # 4 vertical faces
        faces = [
            (b0, b1, t1, t0, nrm(0, 0, -1)),
            (b1, b2, t2, t1, nrm(1, 0, 0)),
            (b2, b3, t3, t2, nrm(0, 0, 1)),
            (b3, b0, t0, t3, nrm(-1, 0, 0)),
        ]
        for q0, q1, q2, q3, n in faces:
            self.add_quad(
                tex_sides,
                q0, q1, q2, q3,
                (0.0, uv_tile_y), (uv_tile_x, uv_tile_y), (uv_tile_x, 0.0), (0.0, 0.0),
                normal=n,
                color=color,
            )
        # Top face
        self.add_quad(
            tex_top,
            t0, t1, t2, t3,
            (0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0),
            normal=(0.0, 1.0, 0.0),
            color=top_color if top_color else color,
        )

    def add_pyramid(
        self,
        tex: str,
        cx: float,
        base_y: float,
        cz: float,
        sx: float,
        sy: float,
        sz: float,
        yaw_rad: float = 0.0,
        color: Color3 = (255, 255, 255),
    ) -> None:
        """Add a 4-sided pyramid/spire resting on base_y."""
        hx, hz = sx * 0.5, sz * 0.5
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)

        def pt(lx: float, ly: float, lz: float) -> Vec3:
            return (cx + lx * c - lz * s, base_y + ly, cz + lx * s + lz * c)

        b0 = pt(-hx, 0, -hz)
        b1 = pt(hx, 0, -hz)
        b2 = pt(hx, 0, hz)
        b3 = pt(-hx, 0, hz)
        apex = pt(0, sy, 0)

        for a, b in [(b0, b1), (b1, b2), (b2, b3), (b3, b0)]:
            n = v_norm(v_cross(v_sub(b, a), v_sub(apex, a)))
            # Ensure outward normal points away from center
            mid = ((a[0] + b[0]) * 0.5 - cx, 0.0, (a[2] + b[2]) * 0.5 - cz)
            if v_dot(n, mid) < 0.0:
                n = v_scale(n, -1.0)
            self.add_triangle(tex, a, b, apex, (0.0, 1.0), (1.0, 1.0), (0.5, 0.0), normal=n, color=color)

    def add_tree(
        self,
        tex_bark: str,
        tex_foliage: str,
        cx: float,
        base_y: float,
        cz: float,
        scale: float = 1.0,
    ) -> None:
        """Add a stylized low-poly park tree."""
        trunk_h = 3.2 * scale
        trunk_w = 0.65 * scale
        self.add_box(tex_bark, tex_bark, cx, base_y, cz, trunk_w, trunk_h, trunk_w)
        # Two stacked foliage tiers
        self.add_pyramid(
            tex_foliage, cx, base_y + trunk_h * 0.75, cz,
            4.2 * scale, 4.5 * scale, 4.2 * scale, yaw_rad=0.2,
        )
        self.add_pyramid(
            tex_foliage, cx, base_y + trunk_h * 0.75 + 2.4 * scale, cz,
            3.1 * scale, 3.8 * scale, 3.1 * scale, yaw_rad=0.95,
        )

    def write(self, path: Path) -> Dict[str, int]:
        """Write binary SPMN v1 file and return summary stats."""
        mat_names = list(self.materials.keys())
        if not mat_names:
            raise ValueError("Cannot write empty SPM mesh")

        # Compute overall bounding box
        min_x = min_y = min_z = float("inf")
        max_x = max_y = max_z = float("-inf")
        for tris in self.materials.values():
            for tri in tris:
                for pos, _, _, _ in tri:
                    min_x = min(min_x, pos[0])
                    min_y = min(min_y, pos[1])
                    min_z = min(min_z, pos[2])
                    max_x = max(max_x, pos[0])
                    max_y = max(max_y, pos[1])
                    max_z = max(max_z, pos[2])

        # Build mesh buffers (chunking if > 65000 vertices)
        buffers: List[Tuple[int, List[Tuple[Vec3, Vec3, Vec2, Color3]], List[int]]] = []
        total_tris = 0
        total_verts = 0

        for mat_id, mat_name in enumerate(mat_names):
            tris = self.materials[mat_name]
            verts: List[Tuple[Vec3, Vec3, Vec2, Color3]] = []
            vmap: Dict[Tuple[Vec3, Vec3, Vec2, Color3], int] = {}
            indices: List[int] = []

            def flush() -> None:
                nonlocal verts, vmap, indices, total_verts
                if indices:
                    buffers.append((mat_id, verts, indices))
                    total_verts += len(verts)
                    verts = []
                    vmap = {}
                    indices = []

            for tri in tris:
                if len(verts) + 3 > 65000:
                    flush()
                for v in tri:
                    key = (
                        (round(v[0][0], 4), round(v[0][1], 4), round(v[0][2], 4)),
                        (round(v[1][0], 3), round(v[1][1], 3), round(v[1][2], 3)),
                        (round(v[2][0], 4), round(v[2][1], 4)),
                        v[3],
                    )
                    idx = vmap.get(key)
                    if idx is None:
                        idx = len(verts)
                        verts.append(v)
                        vmap[key] = idx
                    indices.append(idx)
                total_tris += 1
            flush()

        buf = bytearray()
        # Header: "SP", version=1 + type=2 (SPMN) => (1<<3)|2 = 0x0A
        buf += b"SP"
        buf += struct.pack("<B", (1 << 3) | 2)
        # Flags: read_normal=1, read_vcolor=1, read_tangent=0 => 0x03
        buf += struct.pack("<B", 0x03)
        # Bounding box (6 floats)
        buf += struct.pack("<ffffff", min_x, min_y, min_z, max_x, max_y, max_z)

        # Material table
        buf += struct.pack("<H", len(mat_names))
        for name in mat_names:
            enc = name.encode("utf-8")
            buf += struct.pack("<B", len(enc)) + enc
            buf += struct.pack("<B", 0)  # no second texture

        # Sectors (1 sector for SPMN)
        buf += struct.pack("<H", 1)
        buf += struct.pack("<H", len(buffers))

        for mat_id, verts, indices in buffers:
            has_tex = bool(mat_names[mat_id])
            buf += struct.pack("<IIH", len(verts), len(indices), mat_id)
            for pos, normal, uv, color in verts:
                buf += struct.pack("<fff", pos[0], pos[1], pos[2])
                buf += pack_2_10_10_10_rev(normal)
                if color == (255, 255, 255):
                    buf += struct.pack("<B", 128)
                else:
                    buf += struct.pack("<BBBB", 255, color[0], color[1], color[2])
                if has_tex:
                    buf += struct.pack("<ee", uv[0], uv[1])
            if len(verts) > 255:
                for idx in indices:
                    buf += struct.pack("<H", idx)
            else:
                for idx in indices:
                    buf += struct.pack("<B", idx)

        path.write_bytes(buf)
        return {
            "materials": len(mat_names),
            "buffers": len(buffers),
            "vertices": total_verts,
            "triangles": total_tris,
            "bytes": len(buf),
        }


# ---------------------------------------------------------------------------
# Procedural texture generator
# ---------------------------------------------------------------------------

def make_textures(track_dir: Path, prefix: str, theme: Dict) -> Dict[str, str]:
    """Generate clean procedural PNG textures with track-unique filenames."""
    names = {
        "road": f"{prefix}_road.png",
        "start": f"{prefix}_start.png",
        "curb": f"{prefix}_curb.png",
        "wall": f"{prefix}_wall.png",
        "ground": f"{prefix}_ground.png",
        "water": f"{prefix}_water.png",
        "sand": f"{prefix}_sand.png",
        "building_a": f"{prefix}_building_a.png",
        "building_b": f"{prefix}_building_b.png",
        "glass": f"{prefix}_glass.png",
        "landmark": f"{prefix}_landmark.png",
        "roof": f"{prefix}_roof.png",
        "bark": f"{prefix}_bark.png",
        "foliage": f"{prefix}_foliage.png",
        "arch": f"{prefix}_arch.png",
    }

    # 1. Road texture (asphalt or cobblestone)
    road_img = Image.new("RGB", (256, 256), theme["road_base"])
    d = ImageDraw.Draw(road_img)
    if theme.get("cobble"):
        for y in range(0, 256, 16):
            off = 12 if (y // 16) % 2 else 0
            for x in range(-12, 256, 24):
                shade = ((x * 7 + y * 13) % 24) - 12
                c = tuple(max(0, min(255, ch + shade)) for ch in theme["road_base"])
                d.rectangle((x + off, y, x + off + 21, y + 13), fill=c, outline=(72, 68, 64))
    else:
        for y in range(0, 256, 4):
            for x in range(0, 256, 4):
                shade = ((x * 17 + y * 31) % 14) - 7
                c = tuple(max(0, min(255, ch + shade)) for ch in theme["road_base"])
                d.rectangle((x, y, x + 3, y + 3), fill=c)
    # Edge lines + center dashed line
    d.rectangle((8, 0, 14, 255), fill=(235, 235, 235))
    d.rectangle((241, 0, 247, 255), fill=(235, 235, 235))
    d.rectangle((125, 20, 131, 110), fill=(240, 240, 240))
    d.rectangle((125, 148, 131, 238), fill=(240, 240, 240))
    road_img.save(track_dir / names["road"])

    # 2. Start/finish checkered road texture
    start_img = road_img.copy()
    ds = ImageDraw.Draw(start_img)
    sq = 16
    for row in range(4):
        for col in range(16):
            col_rgb = (245, 245, 245) if (row + col) % 2 == 0 else (25, 25, 25)
            ds.rectangle(
                (col * sq, 96 + row * sq, (col + 1) * sq - 1, 96 + (row + 1) * sq - 1),
                fill=col_rgb,
            )
    start_img.save(track_dir / names["start"])

    # 3. Red-and-white racing curb
    curb = Image.new("RGB", (128, 128), (225, 225, 225))
    dc = ImageDraw.Draw(curb)
    dc.rectangle((0, 0, 127, 63), fill=(210, 38, 38))
    dc.rectangle((0, 64, 127, 127), fill=(242, 242, 242))
    curb.save(track_dir / names["curb"])

    # 4. Trackside barrier wall
    wall = Image.new("RGB", (128, 128), theme["wall_base"])
    dw = ImageDraw.Draw(wall)
    dw.rectangle((0, 0, 127, 20), fill=(210, 42, 42))
    dw.rectangle((0, 20, 127, 36), fill=(240, 240, 240))
    for x in range(0, 128, 32):
        dw.line((x, 36, x, 127), fill=(95, 95, 95), width=2)
    wall.save(track_dir / names["wall"])

    # 5. Ground / park grass
    ground = Image.new("RGB", (256, 256), theme["ground_base"])
    dg = ImageDraw.Draw(ground)
    for y in range(0, 256, 8):
        for x in range(0, 256, 8):
            delta = ((x * 23 + y * 19) % 18) - 9
            c = tuple(max(0, min(255, ch + delta)) for ch in theme["ground_base"])
            dg.rectangle((x, y, x + 7, y + 7), fill=c)
    ground.save(track_dir / names["ground"])

    # 6. Water (lake / Vistula river)
    water = Image.new("RGB", (256, 256), theme["water_base"])
    dwa = ImageDraw.Draw(water)
    for y in range(0, 256, 16):
        for x in range(0, 256, 32):
            off = 16 if (y // 16) % 2 else 0
            c = tuple(min(255, ch + 18) for ch in theme["water_base"])
            dwa.rectangle((x + off, y + 6, x + off + 18, y + 9), fill=c)
    water.save(track_dir / names["water"])

    # 7. Sand / lakeside promenade
    sand = Image.new("RGB", (128, 128), (218, 201, 152))
    sand.save(track_dir / names["sand"])

    # 8. Building facade A (classic European / Polish tenement)
    def save_facade(fname: str, base_rgb: Color3, win_rgb: Color3, cols: int, rows: int) -> None:
        img = Image.new("RGB", (256, 256), base_rgb)
        df = ImageDraw.Draw(img)
        cw = 256 // cols
        rh = 256 // rows
        for r in range(rows):
            for c_idx in range(cols):
                x0 = c_idx * cw + cw // 5
                y0 = r * rh + rh // 5
                x1 = (c_idx + 1) * cw - cw // 5
                y1 = (r + 1) * rh - rh // 5
                df.rectangle((x0, y0, x1, y1), fill=win_rgb, outline=(60, 60, 68))
        img.save(track_dir / fname)

    save_facade(names["building_a"], theme["building_a"], (65, 85, 115), 4, 4)
    save_facade(names["building_b"], theme["building_b"], (85, 105, 130), 4, 5)
    save_facade(names["glass"], (58, 92, 128), (130, 178, 215), 6, 8)
    save_facade(names["landmark"], theme["landmark_base"], (82, 74, 66), 5, 6)

    # 9. Roof tiles
    roof = Image.new("RGB", (128, 128), theme["roof_base"])
    dr = ImageDraw.Draw(roof)
    for y in range(0, 128, 12):
        dr.line((0, y, 127, y), fill=tuple(max(0, ch - 25) for ch in theme["roof_base"]), width=2)
    roof.save(track_dir / names["roof"])

    # 10. Tree bark & foliage
    Image.new("RGB", (64, 64), (102, 72, 46)).save(track_dir / names["bark"])
    fol = Image.new("RGB", (128, 128), (48, 118, 48))
    dfol = ImageDraw.Draw(fol)
    for y in range(0, 128, 16):
        for x in range(0, 128, 16):
            delta = ((x * 11 + y * 29) % 24) - 12
            dfol.ellipse((x, y, x + 15, y + 15), fill=(max(0, 48 + delta), min(255, 122 + delta), max(0, 44 + delta)))
    fol.save(track_dir / names["foliage"])

    # 11. Start/finish overhead gantry banner
    arch = Image.new("RGB", (512, 128), (205, 28, 36))
    da = ImageDraw.Draw(arch)
    da.rectangle((0, 0, 511, 64), fill=(248, 248, 248))
    da.rectangle((0, 64, 511, 127), fill=(214, 24, 38))
    # Simple bold center badge
    da.rectangle((64, 18, 448, 110), fill=(24, 32, 48), outline=(245, 245, 245), width=4)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 36)
    except OSError:
        font = ImageFont.load_default()
    banner_text = theme["banner_text"]
    bbox = da.textbbox((0, 0), banner_text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    da.text(((512 - tw) // 2, (128 - th) // 2 - 4), banner_text, fill=(255, 255, 255), font=font)
    arch.save(track_dir / names["arch"])

    return names


def make_screenshot(
    out_path: Path,
    title: str,
    subtitle: str,
    spline: Sequence[Vec3],
    water_polys: Sequence[Tuple[float, float, float, float]],
    landmarks: Sequence[Tuple[str, float, float]],
    bg_color: Color3,
) -> None:
    """Render a clean 512x384 map preview screenshot for STK's track picker."""
    W, H = 512, 384
    img = Image.new("RGB", (W, H), bg_color)
    draw = ImageDraw.Draw(img)

    xs = [p[0] for p in spline]
    zs = [p[2] for p in spline]
    min_x, max_x = min(xs) - 65, max(xs) + 65
    min_z, max_z = min(zs) - 65, max(zs) + 65
    span = max(max_x - min_x, max_z - min_z, 1.0)
    scale = min((W - 60) / span, (H - 110) / span)
    ox = (W - (max_x - min_x) * scale) * 0.5
    oy = 80 + (H - 100 - (max_z - min_z) * scale) * 0.5

    def to_px(x: float, z: float) -> Tuple[int, int]:
        return int(ox + (x - min_x) * scale), int(oy + (max_z - z) * scale)

    # Water regions
    for wx0, wz0, wx1, wz1 in water_polys:
        p0 = to_px(wx0, wz1)
        p1 = to_px(wx1, wz0)
        draw.rectangle((p0[0], p0[1], p1[0], p1[1]), fill=(44, 118, 184))

    # Track ribbon outline + asphalt
    pts = [to_px(p[0], p[2]) for p in spline]
    pts.append(pts[0])
    draw.line(pts, fill=(220, 48, 48), width=16, joint="curve")
    draw.line(pts, fill=(45, 48, 54), width=10, joint="curve")
    draw.line(pts, fill=(240, 240, 240), width=2, joint="curve")

    # Start marker
    sx, sy = pts[0]
    draw.ellipse((sx - 8, sy - 8, sx + 8, sy + 8), fill=(255, 220, 40), outline=(20, 20, 20), width=2)

    # Landmarks
    try:
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 12)
        font_lg = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        font_sub = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except OSError:
        font_sm = font_lg = font_sub = ImageFont.load_default()

    for label, lx, lz in landmarks:
        px, py = to_px(lx, lz)
        draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(255, 196, 36), outline=(20, 20, 20), width=2)
        draw.text((px + 8, py - 7), label, fill=(255, 255, 255), font=font_sm)

    # Title banner
    draw.rectangle((0, 0, W, 68), fill=(18, 24, 36))
    draw.rectangle((0, 64, W, 68), fill=(214, 24, 38))
    draw.text((18, 10), title, fill=(255, 255, 255), font=font_lg)
    draw.text((20, 42), subtitle, fill=(195, 210, 230), font=font_sub)

    img.save(out_path)


# ---------------------------------------------------------------------------
# Track builder (geometry + STK XML files)
# ---------------------------------------------------------------------------

def build_city_track(
    out_root: Path,
    ident: str,
    display_name: str,
    subtitle: str,
    prefix: str,
    control_points: Sequence[Vec3],
    road_width: float,
    samples_per_seg: int,
    theme: Dict,
    water_rects: Sequence[Tuple[float, float, float, float, float]],
    sand_rects: Sequence[Tuple[float, float, float, float, float]],
    landmarks_fn,
    screenshot_landmarks: Sequence[Tuple[str, float, float]],
) -> Dict[str, object]:
    """Generate a complete SuperTuxKart track directory."""
    track_dir = out_root / ident
    track_dir.mkdir(parents=True, exist_ok=True)

    tex = make_textures(track_dir, prefix, theme)
    spline = catmull_rom_closed(control_points, samples_per_seg)
    n = len(spline)

    # Compute smooth per-point forward/right vectors
    forwards: List[Vec3] = []
    rights: List[Vec3] = []
    for i in range(n):
        prev_p = spline[(i - 1) % n]
        next_p = spline[(i + 1) % n]
        fwd = v_norm((next_p[0] - prev_p[0], 0.0, next_p[2] - prev_p[2]))
        # In STK's left-handed Y-up system (X right, Y up, Z forward):
        # right = up x fwd = (fwd.z, 0, -fwd.x)
        right = v_norm((fwd[2], 0.0, -fwd[0]))
        forwards.append(fwd)
        rights.append(right)

    half_w = road_width * 0.5
    curb_w = 1.4
    wall_h = 1.5
    wall_t = 0.6

    mesh = SPMMeshBuilder()

    # Build road surface, curbs, and trackside barriers
    v_accum = 0.0
    for i in range(n):
        j = (i + 1) % n
        p_a = spline[i]
        p_b = spline[j]
        r_a = rights[i]
        r_b = rights[j]
        seg_len = v_len(v_sub(p_b, p_a))
        v0 = v_accum / 12.0
        v1 = (v_accum + seg_len) / 12.0
        v_accum += seg_len

        al = v_sub(p_a, v_scale(r_a, half_w))
        ar = v_add(p_a, v_scale(r_a, half_w))
        bl = v_sub(p_b, v_scale(r_b, half_w))
        br = v_add(p_b, v_scale(r_b, half_w))

        road_tex = tex["start"] if i == 0 else tex["road"]
        uv_v0 = 0.0 if i == 0 else v0
        uv_v1 = 1.0 if i == 0 else v1

        mesh.add_quad(
            road_tex,
            al, bl, br, ar,
            (0.0, uv_v0), (0.0, uv_v1), (1.0, uv_v1), (1.0, uv_v0),
            normal=(0.0, 1.0, 0.0),
        )

        # Left & right curbs
        al_out = v_add(v_sub(p_a, v_scale(r_a, half_w + curb_w)), (0.0, 0.06, 0.0))
        bl_out = v_add(v_sub(p_b, v_scale(r_b, half_w + curb_w)), (0.0, 0.06, 0.0))
        ar_out = v_add(v_add(p_a, v_scale(r_a, half_w + curb_w)), (0.0, 0.06, 0.0))
        br_out = v_add(v_add(p_b, v_scale(r_b, half_w + curb_w)), (0.0, 0.06, 0.0))

        mesh.add_quad(
            tex["curb"],
            al_out, bl_out, bl, al,
            (0.0, v0 * 2.0), (0.0, v1 * 2.0), (1.0, v1 * 2.0), (1.0, v0 * 2.0),
            normal=(0.0, 1.0, 0.0),
        )
        mesh.add_quad(
            tex["curb"],
            ar, br, br_out, ar_out,
            (0.0, v0 * 2.0), (0.0, v1 * 2.0), (1.0, v1 * 2.0), (1.0, v0 * 2.0),
            normal=(0.0, 1.0, 0.0),
        )

        # Left & right safety barrier walls (inner face + top + outer face)
        al_w0 = al_out
        bl_w0 = bl_out
        al_w1 = v_add(al_out, (0.0, wall_h, 0.0))
        bl_w1 = v_add(bl_out, (0.0, wall_h, 0.0))
        al_w2 = v_sub(al_w1, v_scale(r_a, wall_t))
        bl_w2 = v_sub(bl_w1, v_scale(r_b, wall_t))
        # Inner face facing right (+r)
        mesh.add_quad(
            tex["wall"],
            al_w0, bl_w0, bl_w1, al_w1,
            (v0 * 2.0, 1.0), (v1 * 2.0, 1.0), (v1 * 2.0, 0.0), (v0 * 2.0, 0.0),
            normal=r_a,
        )
        mesh.add_quad(
            tex["wall"],
            al_w2, bl_w2, bl_w1, al_w1,
            (0.0, v0), (0.0, v1), (1.0, v1), (1.0, v0),
            normal=(0.0, 1.0, 0.0),
        )

        ar_w0 = ar_out
        br_w0 = br_out
        ar_w1 = v_add(ar_out, (0.0, wall_h, 0.0))
        br_w1 = v_add(br_out, (0.0, wall_h, 0.0))
        ar_w2 = v_add(ar_w1, v_scale(r_a, wall_t))
        br_w2 = v_add(br_w1, v_scale(r_b, wall_t))
        # Inner face facing left (-r)
        mesh.add_quad(
            tex["wall"],
            br_w0, ar_w0, ar_w1, br_w1,
            (v1 * 2.0, 1.0), (v0 * 2.0, 1.0), (v0 * 2.0, 0.0), (v1 * 2.0, 0.0),
            normal=v_scale(r_a, -1.0),
        )
        mesh.add_quad(
            tex["wall"],
            ar_w1, br_w1, br_w2, ar_w2,
            (0.0, v0), (0.0, v1), (1.0, v1), (1.0, v0),
            normal=(0.0, 1.0, 0.0),
        )

    # Ground plane well below road minimum Y so hills/bridges sit cleanly above
    xs = [p[0] for p in spline]
    zs = [p[2] for p in spline]
    min_y_road = min(p[1] for p in spline)
    ground_y = min_y_road - 0.35
    gx0, gx1 = min(xs) - 240.0, max(xs) + 240.0
    gz0, gz1 = min(zs) - 240.0, max(zs) + 240.0
    mesh.add_quad(
        tex["ground"],
        (gx0, ground_y, gz0), (gx0, ground_y, gz1),
        (gx1, ground_y, gz1), (gx1, ground_y, gz0),
        (0.0, 0.0), (0.0, 40.0), (40.0, 40.0), (40.0, 0.0),
        normal=(0.0, 1.0, 0.0),
    )

    # Water bodies (Pogoria III / Vistula River)
    for wx0, wz0, wx1, wz1, wy in water_rects:
        mesh.add_quad(
            tex["water"],
            (wx0, wy, wz0), (wx0, wy, wz1),
            (wx1, wy, wz1), (wx1, wy, wz0),
            (0.0, 0.0), (0.0, 20.0), (20.0, 20.0), (20.0, 0.0),
            normal=(0.0, 1.0, 0.0),
        )

    # Sand / lakeside beaches
    for sx0, sz0, sx1, sz1, sy in sand_rects:
        mesh.add_quad(
            tex["sand"],
            (sx0, sy, sz0), (sx0, sy, sz1),
            (sx1, sy, sz1), (sx1, sy, sz0),
            (0.0, 0.0), (0.0, 8.0), (8.0, 8.0), (8.0, 0.0),
            normal=(0.0, 1.0, 0.0),
        )

    # Start/finish gantry arch over segment 0
    p0 = spline[0]
    r0 = rights[0]
    yaw0 = math.atan2(-forwards[0][0], forwards[0][2])
    pillar_l = v_sub(p0, v_scale(r0, half_w + 1.8))
    pillar_r = v_add(p0, v_scale(r0, half_w + 1.8))
    mesh.add_box(tex["wall"], tex["wall"], pillar_l[0], p0[1], pillar_l[2], 1.4, 8.5, 1.4, yaw_rad=yaw0)
    mesh.add_box(tex["wall"], tex["wall"], pillar_r[0], p0[1], pillar_r[2], 1.4, 8.5, 1.4, yaw_rad=yaw0)
    mesh.add_box(
        tex["arch"], tex["wall"],
        p0[0], p0[1] + 6.4, p0[2],
        road_width + 4.8, 2.2, 1.2,
        yaw_rad=yaw0,
    )

    # City-specific landmarks, buildings, and trees
    landmarks_fn(mesh, tex, spline, rights, ground_y)

    spm_stats = mesh.write(track_dir / "track.spm")

    # Write materials.xml
    mat_lines = ['<?xml version="1.0" encoding="utf-8"?>', "<materials>"]
    mat_lines.append(f'  <material name="{tex["road"]}" clamping="N"/>')
    mat_lines.append(f'  <material name="{tex["start"]}" clamping="N"/>')
    mat_lines.append(f'  <material name="{tex["curb"]}" clamping="N"/>')
    mat_lines.append(f'  <material name="{tex["wall"]}" clamping="N"/>')
    mat_lines.append(f'  <material name="{tex["ground"]}" clamping="N" slowdown-time="1.0" max-speed="0.7"/>')
    mat_lines.append(f'  <material name="{tex["water"]}" clamping="N" reset="Y" graphical-effect="none"/>')
    mat_lines.append(f'  <material name="{tex["sand"]}" clamping="N" slowdown-time="1.0" max-speed="0.8"/>')
    for k in ("building_a", "building_b", "glass", "landmark", "roof", "bark", "foliage", "arch"):
        mat_lines.append(f'  <material name="{tex[k]}" clamping="N"/>')
    mat_lines.append("</materials>\n")
    (track_dir / "materials.xml").write_text("\n".join(mat_lines), encoding="utf-8")

    # Write quads.xml (p0=rear-right, p1=rear-left, p2=front-left, p3=front-right)
    quad_lines = ['<?xml version="1.0" encoding="utf-8"?>', "<quads>"]
    for i in range(n):
        j = (i + 1) % n
        p_a, p_b = spline[i], spline[j]
        r_a, r_b = rights[i], rights[j]
        q_rr = v_add(v_add(p_a, v_scale(r_a, half_w)), (0.0, 0.02, 0.0))
        q_rl = v_add(v_sub(p_a, v_scale(r_a, half_w)), (0.0, 0.02, 0.0))
        q_fl = v_add(v_sub(p_b, v_scale(r_b, half_w)), (0.0, 0.02, 0.0))
        q_fr = v_add(v_add(p_b, v_scale(r_b, half_w)), (0.0, 0.02, 0.0))
        if i == 0:
            quad_lines.append(
                f'  <quad p0="{q_rr[0]:.3f} {q_rr[1]:.3f} {q_rr[2]:.3f}" '
                f'p1="{q_rl[0]:.3f} {q_rl[1]:.3f} {q_rl[2]:.3f}" '
                f'p2="{q_fl[0]:.3f} {q_fl[1]:.3f} {q_fl[2]:.3f}" '
                f'p3="{q_fr[0]:.3f} {q_fr[1]:.3f} {q_fr[2]:.3f}"/>'
            )
        elif i == n - 1:
            quad_lines.append(
                f'  <quad p0="{i-1}:3" p1="{i-1}:2" p2="0:1" p3="0:0"/>'
            )
        else:
            quad_lines.append(
                f'  <quad p0="{i-1}:3" p1="{i-1}:2" '
                f'p2="{q_fl[0]:.3f} {q_fl[1]:.3f} {q_fl[2]:.3f}" '
                f'p3="{q_fr[0]:.3f} {q_fr[1]:.3f} {q_fr[2]:.3f}"/>'
            )
    quad_lines.append("</quads>\n")
    (track_dir / "quads.xml").write_text("\n".join(quad_lines), encoding="utf-8")

    # Write graph.xml
    graph_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        "<graph>\n"
        f'  <node-list from-quad="0" to-quad="{n - 1}"/>\n'
        f'  <edge-loop from="0" to="{n - 1}"/>\n'
        "</graph>\n"
    )
    (track_dir / "graph.xml").write_text(graph_xml, encoding="utf-8")

    # Write track.xml
    track_xml = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        f'<track name                   = "{display_name}"\n'
        '       version                = "7"\n'
        '       groups                 = "standard"\n'
        '       designer               = "Polish Cities Pack"\n'
        '       screenshot             = "screenshot.png"\n'
        '       smooth-normals         = "true"\n'
        '       default-number-of-laps = "3">\n'
        "</track>\n"
    )
    (track_dir / "track.xml").write_text(track_xml, encoding="utf-8")

    # Write scene.xml (sun, sky, track model, start grid, items, nitros, checklines)
    scene_lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        "<scene>",
        '  <track model="track.spm" x="0" y="0" z="0"/>',
        '  <default-start forwards-distance="1.5" sidewards-distance="3.0" upwards-distance="0.1" karts-per-row="2"/>',
        f'  <sun xyz="{theme["sun_xyz"]}" ambient="{theme["ambient"]}" '
        f'sun-specular="{theme["sun_spec"]}" sun-diffuse="{theme["sun_diff"]}" '
        f'fog="true" fog-color="{theme["fog_color"]}" fog-density="0.0012" fog-start="120.0" fog-end="650.0"/>',
        f'  <sky-color rgb="{theme["sky_rgb"]}"/>',
    ]

    # Place gift boxes in rows of 3 at 4 evenly spaced spots
    for frac in (0.14, 0.39, 0.64, 0.87):
        idx = int(n * frac) % n
        cp = spline[idx]
        cr = rights[idx]
        for lat in (-4.2, 0.0, 4.2):
            pos = v_add(cp, v_scale(cr, lat))
            scene_lines.append(
                f'  <item x="{pos[0]:.2f}" y="{pos[1] + 0.5:.2f}" z="{pos[2]:.2f}"/>'
            )

    # Place nitro canisters along straights & corners
    for k in range(8):
        idx = int(n * ((k + 0.5) / 8.0)) % n
        cp = spline[idx]
        cr = rights[idx]
        lat = -3.5 if k % 2 == 0 else 3.5
        tag = "big-nitro" if k % 2 == 0 else "small-nitro"
        pos = v_add(cp, v_scale(cr, lat))
        scene_lines.append(
            f'  <{tag} x="{pos[0]:.2f}" y="{pos[1] + 0.5:.2f}" z="{pos[2]:.2f}"/>'
        )

    # Place 3 fun banana hazards off-center
    for frac, lat in ((0.27, 4.5), (0.52, -4.5), (0.76, 3.8)):
        idx = int(n * frac) % n
        pos = v_add(spline[idx], v_scale(rights[idx], lat))
        scene_lines.append(
            f'  <banana x="{pos[0]:.2f}" y="{pos[1] + 0.4:.2f}" z="{pos[2]:.2f}"/>'
        )

    # Checklines: lap line (0) + two activation checkpoints (1 at 1/3, 2 at 2/3)
    def checkline_pts(idx: int) -> Tuple[Vec3, Vec3, float]:
        cp = spline[idx]
        cr = rights[idx]
        p_left = v_sub(cp, v_scale(cr, half_w + 3.0))
        p_right = v_add(cp, v_scale(cr, half_w + 3.0))
        return p_left, p_right, cp[1] - 1.0

    c1_l, c1_r, c1_y = checkline_pts(n // 3)
    c2_l, c2_r, c2_y = checkline_pts((2 * n) // 3)
    scene_lines.extend([
        "  <checks>",
        '    <check-lap kind="lap" same-group="0" other-ids="1" active="false"/>',
        f'    <check-line kind="activate" p1="{c1_l[0]:.2f} {c1_l[2]:.2f}" p2="{c1_r[0]:.2f} {c1_r[2]:.2f}" '
        f'min-height="{c1_y:.2f}" same-group="1" other-ids="2" active="true"/>',
        f'    <check-line kind="activate" p1="{c2_l[0]:.2f} {c2_l[2]:.2f}" p2="{c2_r[0]:.2f} {c2_r[2]:.2f}" '
        f'min-height="{c2_y:.2f}" same-group="2" other-ids="0" active="false"/>',
        "  </checks>",
        "</scene>\n",
    ])
    (track_dir / "scene.xml").write_text("\n".join(scene_lines), encoding="utf-8")

    # Screenshot preview
    make_screenshot(
        out_path=track_dir / "screenshot.png",
        title=display_name,
        subtitle=subtitle,
        spline=spline,
        water_polys=[(w[0], w[1], w[2], w[3]) for w in water_rects],
        landmarks=screenshot_landmarks,
        bg_color=theme["ground_base"],
    )

    return {
        "ident": ident,
        "name": display_name,
        "quads": n,
        "length_m": round(v_accum, 1),
        "spm": spm_stats,
    }


# ---------------------------------------------------------------------------
# City Track Definitions
# ---------------------------------------------------------------------------

def _place_urban_block_row(
    mesh: SPMMeshBuilder,
    tex: Dict[str, str],
    spline: Sequence[Vec3],
    rights: Sequence[Vec3],
    ground_y: float,
    indices: Sequence[int],
    side: float,
    dist: float,
    heights: Sequence[float],
    tex_key: str = "building_a",
    color_palette: Sequence[Color3] = ((255, 255, 255),),
) -> None:
    """Place a row of buildings offset from the track along selected spline indices."""
    n = len(spline)
    for k, idx in enumerate(indices):
        idx = idx % n
        p = spline[idx]
        r = rights[idx]
        nxt = spline[(idx + 1) % n]
        fwd = v_norm((nxt[0] - p[0], 0.0, nxt[2] - p[2]))
        yaw = math.atan2(-fwd[0], fwd[2])
        pos = v_add(p, v_scale(r, side * dist))
        h = heights[k % len(heights)]
        c = color_palette[k % len(color_palette)]
        mesh.add_box(
            tex[tex_key], tex["roof"],
            pos[0], ground_y, pos[2],
            14.0, h, 14.0,
            yaw_rad=yaw, uv_tile_x=2.0, uv_tile_y=max(1.0, h / 6.0),
            color=c,
        )


def build_dabrowa_gornicza(out_root: Path) -> Dict[str, object]:
    # Scenic circuit: Plac Wolności (Pałac Kultury Zagłębia) -> Al. Kościuszki ->
    # Park Hallera -> Pogoria III lakeside sweep -> industrial Zagłębie return
    pts: List[Vec3] = [
        (0.0, 0.0, 0.0),          # Start/Finish on Aleja Kościuszki by Plac Wolności
        (0.0, 0.5, 95.0),         # Straight past Pałac Kultury Zagłębia
        (45.0, 2.0, 170.0),       # Sweep toward Park Hallera
        (135.0, 1.5, 200.0),      # Park Hallera curve
        (230.0, 0.2, 165.0),      # Approach to Pogoria III lakefront
        (275.0, 0.0, 80.0),       # Pogoria III western shore
        (255.0, 0.0, -20.0),      # Pogoria III lakeside chicane
        (285.0, 0.4, -105.0),     # Pogoria III pier curve
        (210.0, 2.2, -165.0),     # Climb away from lake
        (110.0, 3.5, -145.0),     # Zagłębie ridge fast sweep
        (30.0, 1.8, -110.0),      # Return bend toward Centrum
        (-10.0, 0.3, -60.0),      # Final corner onto start straight
    ]

    def add_landmarks(mesh: SPMMeshBuilder, tex: Dict[str, str], spline, rights, ground_y: float) -> None:
        # 1. Pałac Kultury Zagłębia (classical sandstone palace + columned portico on left of start straight)
        mesh.add_box(tex["landmark"], tex["roof"], -42.0, ground_y, 48.0, 34.0, 19.0, 52.0, uv_tile_x=3.0, uv_tile_y=2.0)
        mesh.add_box(tex["landmark"], tex["roof"], -23.0, ground_y, 48.0, 8.0, 16.0, 28.0, uv_tile_x=2.0, uv_tile_y=2.0)
        for cz in (36.0, 42.0, 48.0, 54.0, 60.0):
            mesh.add_box(tex["wall"], tex["wall"], -19.5, ground_y, cz, 1.4, 15.5, 1.4)
        mesh.add_pyramid(tex["roof"], -42.0, ground_y + 19.0, 48.0, 36.0, 5.5, 54.0)

        # 2. Pogoria III beach pier jutting into the eastern lake
        mesh.add_box(tex["bark"], tex["sand"], 318.0, 0.25, 20.0, 38.0, 0.5, 6.0)
        mesh.add_box(tex["landmark"], tex["roof"], 335.0, 0.75, 20.0, 8.0, 5.0, 8.0)

        # 3. Industrial Zagłębie mine headframe (Szyb) in the southern skyline
        sx, sz = 140.0, -210.0
        mesh.add_box(tex["building_b"], tex["roof"], sx, ground_y, sz, 18.0, 14.0, 18.0)
        mesh.add_box(tex["wall"], tex["wall"], sx - 5.0, ground_y + 14.0, sz, 2.2, 28.0, 2.2, color=(190, 60, 50))
        mesh.add_box(tex["wall"], tex["wall"], sx + 5.0, ground_y + 14.0, sz, 2.2, 28.0, 2.2, color=(190, 60, 50))
        mesh.add_box(tex["wall"], tex["wall"], sx, ground_y + 39.0, sz, 14.0, 3.0, 5.0, color=(200, 65, 55))

        # 4. Park Hallera tree groves (inside northern loop)
        for tx, tz, sc in [
            (78.0, 145.0, 1.3), (105.0, 155.0, 1.5), (132.0, 142.0, 1.2),
            (158.0, 152.0, 1.4), (92.0, 118.0, 1.1), (125.0, 112.0, 1.3),
            (168.0, 118.0, 1.2), (195.0, 95.0, 1.4), (180.0, 45.0, 1.2),
            (55.0, 75.0, 1.3), (75.0, 35.0, 1.1), (110.0, -85.0, 1.3),
        ]:
            mesh.add_tree(tex["bark"], tex["foliage"], tx, ground_y, tz, scale=sc)

        # 5. Centrum & Zagłębie urban blocks
        _place_urban_block_row(
            mesh, tex, spline, rights, ground_y,
            indices=[18, 22, 26, 98, 104, 110, 116],
            side=-1.0, dist=26.0, heights=[16.0, 22.0, 18.0, 24.0],
            tex_key="building_a",
            color_palette=[(240, 232, 215), (225, 215, 200), (215, 225, 235)],
        )

    theme = {
        "road_base": (62, 64, 68),
        "wall_base": (165, 165, 168),
        "ground_base": (74, 126, 62),
        "water_base": (36, 116, 182),
        "building_a": (218, 206, 184),
        "building_b": (175, 182, 190),
        "landmark_base": (228, 214, 182),
        "roof_base": (146, 68, 52),
        "banner_text": "DABROWA GORNICZA",
        "sun_xyz": "180 240 120",
        "ambient": "125 130 140",
        "sun_spec": "255 250 235",
        "sun_diff": "255 248 232",
        "fog_color": "175 205 235",
        "sky_rgb": "115 178 238",
    }

    return build_city_track(
        out_root=out_root,
        ident="dabrowa_gornicza",
        display_name="Dąbrowa Górnicza",
        subtitle="Pogoria III & Pałac Kultury Zagłębia",
        prefix="dg",
        control_points=pts,
        road_width=19.0,
        samples_per_seg=10,
        theme=theme,
        water_rects=[(292.0, -160.0, 480.0, 210.0, -0.15)],
        sand_rects=[(270.0, -140.0, 298.0, 185.0, -0.22)],
        landmarks_fn=add_landmarks,
        screenshot_landmarks=[
            ("PKZ / Centrum", -42.0, 48.0),
            ("Park Hallera", 125.0, 145.0),
            ("Pogoria III", 335.0, 20.0),
        ],
    )


def build_krakow(out_root: Path) -> Dict[str, object]:
    # Historic circuit: Rynek Główny (Sukiennice & Kościół Mariacki) -> Planty ->
    # Wawel Castle hill climb -> Bulwary Wiślane (Vistula River sweep) -> Old Town return
    pts: List[Vec3] = [
        (0.0, 0.0, 0.0),          # Start/Finish on Rynek Główny west edge
        (0.0, 0.0, 88.0),         # North along Rynek Główny past Sukiennice
        (68.0, 0.5, 130.0),       # Corner past St. Mary's Basilica (Kościół Mariacki)
        (145.0, 1.0, 105.0),      # Planty eastern park curve
        (170.0, 2.5, 25.0),       # Down toward Wawel approach
        (148.0, 5.5, -62.0),      # Wawel Hill climb bend
        (92.0, 4.0, -125.0),      # Looping below Wawel Castle walls
        (10.0, 0.8, -145.0),      # Descending onto Bulwary Wiślane
        (-85.0, 0.0, -120.0),     # Fast sweep along the Vistula River
        (-132.0, 0.4, -52.0),     # Vistula bend S-curve
        (-102.0, 0.8, 22.0),      # Planty western boulevard
        (-52.0, 0.2, -32.0),      # Old Town chicane back to Rynek
    ]

    def add_landmarks(mesh: SPMMeshBuilder, tex: Dict[str, str], spline, rights, ground_y: float) -> None:
        # 1. Sukiennice (Cloth Hall) in the center of Rynek Główny
        mesh.add_box(tex["landmark"], tex["roof"], 42.0, ground_y, 52.0, 18.0, 12.0, 52.0, uv_tile_x=2.0, uv_tile_y=2.0)
        mesh.add_box(tex["landmark"], tex["roof"], 42.0, ground_y + 12.0, 52.0, 20.0, 2.4, 54.0, color=(240, 220, 185))
        mesh.add_pyramid(tex["roof"], 42.0, ground_y + 14.4, 52.0, 18.0, 4.5, 52.0)

        # 2. Kościół Mariacki (St. Mary's Basilica — iconic brick church with two asymmetric towers!)
        mx, mz = 86.0, 74.0
        mesh.add_box(tex["building_b"], tex["roof"], mx, ground_y, mz, 22.0, 22.0, 32.0, color=(185, 92, 68))
        # Taller North Tower (Hejnalica) with gothic spire
        mesh.add_box(tex["building_b"], tex["roof"], mx - 8.0, ground_y, mz - 14.0, 9.0, 46.0, 9.0, color=(180, 86, 62))
        mesh.add_pyramid(tex["glass"], mx - 8.0, ground_y + 46.0, mz - 14.0, 8.5, 16.0, 8.5, color=(70, 130, 115))
        # Shorter South Tower with cupola
        mesh.add_box(tex["building_b"], tex["roof"], mx + 8.0, ground_y, mz - 14.0, 9.0, 36.0, 9.0, color=(180, 86, 62))
        mesh.add_pyramid(tex["glass"], mx + 8.0, ground_y + 36.0, mz - 14.0, 9.0, 9.0, 9.0, color=(70, 130, 115))

        # 3. Wawel Castle (Zamek Królewski na Wawelu) perched on its green hill overlooking the Vistula
        wx, wz = 72.0, -78.0
        # Green hill mound
        mesh.add_box(tex["ground"], tex["ground"], wx, ground_y, wz, 56.0, 8.0, 48.0)
        # Fortified brick & stone walls
        mesh.add_box(tex["building_b"], tex["roof"], wx, ground_y + 8.0, wz, 46.0, 11.0, 38.0, color=(205, 145, 108))
        # Royal Palace wings + red tile roofs
        mesh.add_box(tex["landmark"], tex["roof"], wx - 8.0, ground_y + 19.0, wz - 6.0, 22.0, 13.0, 20.0)
        mesh.add_pyramid(tex["roof"], wx - 8.0, ground_y + 32.0, wz - 6.0, 24.0, 6.5, 22.0)
        # Sigismund Tower (Wieża Zygmuntowska) & Watchtower
        mesh.add_box(tex["landmark"], tex["roof"], wx + 15.0, ground_y + 19.0, wz + 10.0, 9.0, 24.0, 9.0)
        mesh.add_pyramid(tex["roof"], wx + 15.0, ground_y + 43.0, wz + 10.0, 9.5, 9.0, 9.5, color=(175, 58, 42))
        mesh.add_box(tex["building_b"], tex["roof"], wx - 18.0, ground_y + 19.0, wz + 12.0, 8.0, 19.0, 8.0, color=(190, 95, 72))
        mesh.add_pyramid(tex["roof"], wx - 18.0, ground_y + 38.0, wz + 12.0, 8.5, 7.0, 8.5)

        # 4. Planty park trees ringing the Old Town
        for tx, tz, sc in [
            (130.0, 58.0, 1.3), (138.0, 18.0, 1.2), (118.0, 135.0, 1.4),
            (32.0, 152.0, 1.3), (-35.0, 112.0, 1.4), (-78.0, 68.0, 1.3),
            (-115.0, 55.0, 1.2), (-68.0, -78.0, 1.3), (-20.0, -95.0, 1.2),
        ]:
            mesh.add_tree(tex["bark"], tex["foliage"], tx, ground_y, tz, scale=sc)

        # 5. Pastel Kraków Old Town townhouses (Kamienice)
        _place_urban_block_row(
            mesh, tex, spline, rights, ground_y,
            indices=[4, 9, 14, 24, 30, 36, 102, 108],
            side=-1.0, dist=24.0, heights=[15.0, 18.0, 16.0, 20.0],
            tex_key="building_a",
            color_palette=[(245, 224, 178), (235, 195, 165), (225, 232, 205), (242, 210, 195)],
        )

    theme = {
        "road_base": (94, 88, 82),
        "cobble": True,
        "wall_base": (182, 166, 142),
        "ground_base": (78, 122, 66),
        "water_base": (42, 108, 158),
        "building_a": (235, 212, 172),
        "building_b": (196, 118, 92),
        "landmark_base": (238, 222, 188),
        "roof_base": (168, 62, 44),
        "banner_text": "KRAKOW GRAND PRIX",
        "sun_xyz": "-160 190 140",
        "ambient": "135 125 118",
        "sun_spec": "255 232 195",
        "sun_diff": "255 228 190",
        "fog_color": "225 205 182",
        "sky_rgb": "135 178 228",
    }

    return build_city_track(
        out_root=out_root,
        ident="krakow",
        display_name="Kraków",
        subtitle="Rynek Główny, Wawel & Bulwary Wiślane",
        prefix="krk",
        control_points=pts,
        road_width=18.5,
        samples_per_seg=10,
        theme=theme,
        water_rects=[(-280.0, -320.0, 260.0, -162.0, -0.2)],
        sand_rects=[],
        landmarks_fn=add_landmarks,
        screenshot_landmarks=[
            ("Rynek / Sukiennice", 42.0, 52.0),
            ("Kościół Mariacki", 86.0, 74.0),
            ("Wawel", 72.0, -78.0),
        ],
    )


def build_warszawa(out_root: Path) -> Dict[str, object]:
    # High-speed metropolitan GP: Aleje Jerozolimskie -> Rondo Dmowskiego ->
    # Marszałkowska past PKiN & glass skyscrapers -> Plac Zamkowy (Royal Castle) ->
    # Wisłostrada expressway along Vistula -> Most Poniatowskiego bridge crest
    pts: List[Vec3] = [
        (0.0, 0.0, 0.0),          # Start/Finish on Marszałkowska facing PKiN
        (0.0, 0.0, 125.0),        # Fast straight past PKiN & Śródmieście
        (25.0, 0.6, 225.0),       # Krakowskie Przedmieście approach
        (115.0, 1.5, 255.0),      # Plac Zamkowy (Royal Castle & Sigismund's Column)
        (210.0, 0.4, 210.0),      # Descent toward Wisłostrada
        (248.0, 0.0, 105.0),      # High-speed Wisłostrada straight along Vistula
        (248.0, 0.0, -25.0),      # Continued riverfront straight
        (235.0, 4.5, -135.0),     # Climb onto Most Poniatowskiego overpass crest
        (145.0, 6.0, -185.0),     # Elevated bridge straight over Aleje Jerozolimskie
        (45.0, 2.5, -165.0),      # Descent toward Rondo Dmowskiego
        (-25.0, 0.4, -110.0),     # Wide sweeping Rondo Dmowskiego bend
        (-15.0, 0.0, -52.0),      # Exit onto Marszałkowska start straight
    ]

    def add_landmarks(mesh: SPMMeshBuilder, tex: Dict[str, str], spline, rights, ground_y: float) -> None:
        # 1. Pałac Kultury i Nauki (PKiN) — iconic multi-tiered Art Deco skyscraper & spire!
        px, pz = 92.0, 65.0
        # Broad base plinth
        mesh.add_box(tex["landmark"], tex["roof"], px, ground_y, pz, 62.0, 18.0, 62.0, uv_tile_x=4.0, uv_tile_y=2.0)
        # Four corner wings
        for dx, dz in [(-24, -24), (24, -24), (24, 24), (-24, 24)]:
            mesh.add_box(tex["landmark"], tex["roof"], px + dx, ground_y + 18.0, pz + dz, 16.0, 22.0, 16.0)
        # Mid-tier central tower
        mesh.add_box(tex["landmark"], tex["roof"], px, ground_y + 18.0, pz, 34.0, 46.0, 34.0, uv_tile_x=3.0, uv_tile_y=4.0)
        # Upper clock-tower tier
        mesh.add_box(tex["landmark"], tex["roof"], px, ground_y + 64.0, pz, 20.0, 24.0, 20.0, uv_tile_x=2.0, uv_tile_y=3.0)
        # Crown + spire
        mesh.add_box(tex["landmark"], tex["roof"], px, ground_y + 88.0, pz, 11.0, 14.0, 11.0)
        mesh.add_pyramid(tex["wall"], px, ground_y + 102.0, pz, 7.0, 32.0, 7.0, color=(235, 228, 210))

        # 2. Modern Śródmieście glass skyscraper cluster (Varso / Złota 44 / Warsaw Spire vibe)
        for sx, sz, w, d, h in [
            (-52.0, 68.0, 22.0, 22.0, 96.0),
            (-62.0, 118.0, 20.0, 24.0, 78.0),
            (-48.0, 18.0, 18.0, 20.0, 68.0),
            (-78.0, 42.0, 24.0, 18.0, 84.0),
            (46.0, -30.0, 20.0, 20.0, 64.0),
        ]:
            mesh.add_box(tex["glass"], tex["glass"], sx, ground_y, sz, w, h, d, uv_tile_x=3.0, uv_tile_y=max(4.0, h / 12.0))
        # Tall antenna spire on the tallest glass tower (Varso nod)
        mesh.add_pyramid(tex["wall"], -52.0, ground_y + 96.0, 68.0, 3.0, 28.0, 3.0, color=(215, 225, 238))

        # 3. Royal Castle (Zamek Królewski) & Sigismund's Column at Plac Zamkowy
        rx, rz = 122.0, 198.0
        mesh.add_box(tex["building_b"], tex["roof"], rx, ground_y, rz, 44.0, 18.0, 28.0, color=(205, 112, 86))
        mesh.add_pyramid(tex["roof"], rx, ground_y + 18.0, rz, 46.0, 6.0, 30.0)
        # Clock tower
        mesh.add_box(tex["building_b"], tex["roof"], rx, ground_y + 18.0, rz + 12.0, 8.0, 16.0, 8.0, color=(205, 112, 86))
        mesh.add_pyramid(tex["glass"], rx, ground_y + 34.0, rz + 12.0, 8.5, 9.0, 8.5, color=(68, 128, 112))
        # Sigismund's Column (Kolumna Zygmunta)
        mesh.add_box(tex["wall"], tex["wall"], rx - 30.0, ground_y, rz + 22.0, 5.0, 4.0, 5.0)
        mesh.add_box(tex["building_b"], tex["wall"], rx - 30.0, ground_y + 4.0, rz + 22.0, 1.8, 18.0, 1.8, color=(155, 108, 92))
        mesh.add_box(tex["landmark"], tex["landmark"], rx - 30.0, ground_y + 22.0, rz + 22.0, 2.2, 3.5, 2.2, color=(80, 95, 85))

        # 4. City parks (Ogród Saski & riverfront greenery)
        for tx, tz, sc in [
            (46.0, 155.0, 1.3), (72.0, 162.0, 1.4), (58.0, 182.0, 1.2),
            (178.0, 130.0, 1.3), (188.0, 55.0, 1.2), (182.0, -35.0, 1.3),
            (132.0, -95.0, 1.4), (72.0, -108.0, 1.2),
        ]:
            mesh.add_tree(tex["bark"], tex["foliage"], tx, ground_y, tz, scale=sc)

        # 5. Warsaw boulevard blocks along outer west/south avenues
        _place_urban_block_row(
            mesh, tex, spline, rights, ground_y,
            indices=[26, 32, 92, 98, 104, 112],
            side=-1.0, dist=28.0, heights=[26.0, 34.0, 22.0, 30.0],
            tex_key="building_a",
            color_palette=[(228, 222, 212), (212, 218, 226), (235, 225, 208)],
        )

    theme = {
        "road_base": (52, 55, 62),
        "wall_base": (158, 162, 168),
        "ground_base": (72, 114, 68),
        "water_base": (34, 96, 154),
        "building_a": (212, 210, 206),
        "building_b": (196, 116, 92),
        "landmark_base": (224, 216, 198),
        "roof_base": (148, 64, 48),
        "banner_text": "WARSZAWA GP",
        "sun_xyz": "-200 165 90",
        "ambient": "120 120 135",
        "sun_spec": "255 225 190",
        "sun_diff": "255 222 185",
        "fog_color": "205 188 195",
        "sky_rgb": "104 148 214",
    }

    return build_city_track(
        out_root=out_root,
        ident="warszawa",
        display_name="Warszawa",
        subtitle="PKiN, Śródmieście, Plac Zamkowy & Wisła",
        prefix="waw",
        control_points=pts,
        road_width=20.0,
        samples_per_seg=10,
        theme=theme,
        water_rects=[(274.0, -240.0, 480.0, 300.0, -0.2)],
        sand_rects=[],
        landmarks_fn=add_landmarks,
        screenshot_landmarks=[
            ("PKiN", 92.0, 65.0),
            ("Plac Zamkowy", 122.0, 198.0),
            ("Wisła", 320.0, 40.0),
        ],
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate playable SuperTuxKart tracks for Dąbrowa Górnicza, Kraków, and Warszawa."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/tracks"),
        help="Root directory where track folders will be created (default: data/tracks).",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    builders = [
        build_dabrowa_gornicza,
        build_krakow,
        build_warszawa,
    ]
    for fn in builders:
        info = fn(args.output_dir)
        spm = info["spm"]
        print(
            f"Generated {info['name']} ({info['ident']}): "
            f"{info['length_m']}m, {info['quads']} quads, "
            f"{spm['triangles']} tris, {spm['vertices']} verts, "
            f"{spm['bytes'] // 1024} KiB SPM"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
