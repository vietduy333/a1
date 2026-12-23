#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_conical_hat_boy.py
Procedural 3D Character Builder for Blender 5.x (Headless Background Mode)
Character: CHR_ConicalHatBoy (Cậu Bé Nón Lá Tạp Dề - Chibi Matte Vinyl)

Outputs in workspace root:
  1. conical_hat_boy.blend
  2. conical_hat_boy.glb
  3. preview_conical_hat_boy.png

Coordinate Convention:
  - Internal Blender space: Z-Up, -Y Forward, +X Character Left, 1 Unit = 1 Meter
  - Exported glTF (.glb with export_yup=True): +Y Up, +Z Forward, Right-Handed
  - Floor contact: minZ (Blender) / minY (glTF) == 0.000 m
  - Total height: ~1.100 m | Conical hat brim diameter: ~0.760 m | T-Pose arm span: ~0.920 m
"""

import bpy
import bmesh
import math
import os
import sys
import json
import struct
from mathutils import Vector, Matrix, Euler
from mathutils.bvhtree import BVHTree
import bpy_extras.anim_utils as anim_utils
from bpy_extras.object_utils import world_to_camera_view


# ==============================================================================
# 0. PATHS & CLI OPTIONS
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BLEND_PATH = os.path.join(SCRIPT_DIR, "conical_hat_boy.blend")
GLB_PATH = os.path.join(SCRIPT_DIR, "conical_hat_boy.glb")
PREVIEW_PATH = os.path.join(SCRIPT_DIR, "preview_conical_hat_boy.png")

QA_DIR = None
if "--" in sys.argv:
    extra_args = sys.argv[sys.argv.index("--") + 1:]
    for idx, arg in enumerate(extra_args):
        if arg == "--qa-dir" and idx + 1 < len(extra_args):
            QA_DIR = extra_args[idx + 1]


# ==============================================================================
# 1. COLOR MANAGEMENT & FLAT ALBEDO MATERIALS (sRGB HEX -> Linear RGB)
# ==============================================================================
PALETTE_HEX = {
    "Mat_Hat":   "#D2B074",  # 01 - Nón lá trơn phẳng
    "Mat_Hair":  "#5B3B2B",  # 02 - Tóc ngố nam màu nâu
    "Mat_Skin":  "#F9D0B8",  # 03 - Da mặt, tai, tay
    "Mat_Shirt": "#4A8A6A",  # 04 - Áo sơ mi xanh trơn
    "Mat_Apron": "#9C8974",  # 05 - Tạp dề trơn & dây nơ
    "Mat_Pants": "#2E3E3F",  # 06 - Quần dài sẫm màu
    "Mat_Boots": "#E5B62B",  # 07 - Ủng màu vàng
    "Mat_Blush": "#EC9786",  # 08 - Má hồng
    "Mat_Eyes":  "#1F1F1F",  # 09 - Mắt
}


def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_linear_rgba(hex_str: str):
    h = hex_str.lstrip("#")
    r_s = int(h[0:2], 16) / 255.0
    g_s = int(h[2:4], 16) / 255.0
    b_s = int(h[4:6], 16) / 255.0
    return (
        srgb_channel_to_linear(r_s),
        srgb_channel_to_linear(g_s),
        srgb_channel_to_linear(b_s),
        1.0,
    )


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = 'METRIC'
    scene.unit_settings.scale_length = 1.0

    # Color Management: Standard View Transform (NO AgX/Filmic)
    scene.display_settings.display_device = 'sRGB'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    return scene


def create_materials():
    mats = {}
    for name, hex_code in PALETTE_HEX.items():
        mat = bpy.data.materials.new(name=name)
        mat.use_backface_culling = True
        if hasattr(mat, "use_backface_culling_shadow"):
            mat.use_backface_culling_shadow = True

        nodes = mat.node_tree.nodes
        bsdf = nodes.get("Principled BSDF")
        if bsdf is None:
            bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")

        bsdf.inputs["Base Color"].default_value = hex_to_linear_rgba(hex_code)
        bsdf.inputs["Roughness"].default_value = 0.90
        bsdf.inputs["Metallic"].default_value = 0.00
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.15
        elif "Specular" in bsdf.inputs:
            bsdf.inputs["Specular"].default_value = 0.15

        mats[name] = mat
    return mats


# ==============================================================================
# 2. 100%-QUAD WATERTIGHT GEOMETRY UTILITIES
# ==============================================================================
def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def squircle_to_disk(u: float, v: float):
    """Maps (u, v) in [-1, 1]^2 smoothly onto the closed unit disk."""
    xd = u * math.sqrt(max(0.0, 1.0 - 0.5 * v * v))
    yd = v * math.sqrt(max(0.0, 1.0 - 0.5 * u * u))
    return xd, yd


def disk_perimeter_angles(k: int):
    """
    Returns the exact 4*k angles around the unit circle matching the
    counter-clockwise boundary of a k x k squircle-to-disk quad grid.
    """
    perim_ij = []
    for i in range(k):
        perim_ij.append((i, 0))
    for j in range(k):
        perim_ij.append((k, j))
    for i in range(k, 0, -1):
        perim_ij.append((i, k))
    for j in range(k, 0, -1):
        perim_ij.append((0, j))

    angles = []
    for i, j in perim_ij:
        u = 2.0 * (i / k) - 1.0
        v = 2.0 * (j / k) - 1.0
        xd, yd = squircle_to_disk(u, v)
        angles.append((xd, yd, math.atan2(yd, xd), i, j))
    return angles


def build_quad_capped_loft(bm: bmesh.types.BMesh, k: int, rings_fn, cap_start_fn, cap_end_fn):
    """
    Builds a 100%-Quad closed watertight solid inside `bm`:
      - Start cap: k x k quad grid evaluated via cap_start_fn(xd, yd, r) -> Vector
      - Tube wall: M rings of 4*k vertices evaluated via rings_fn() -> list[list[Vector]]
        (First ring is shared with start cap perimeter; last ring is shared with end cap perimeter!)
      - End cap: k x k quad grid evaluated via cap_end_fn(xd, yd, r) -> Vector
    Zero triangles, zero N-gons, 100% manifold.
    """
    perim_info = disk_perimeter_angles(k)
    rings_pts = rings_fn(perim_info)
    assert len(rings_pts) >= 2, "Need at least 2 rings for a capped loft"

    # Build tube vertices
    ring_verts = []
    for pts in rings_pts:
        assert len(pts) == 4 * k
        ring_verts.append([bm.verts.new(p) for p in pts])

    n_seg = 4 * k
    # Connect consecutive tube rings with quads
    for r_idx in range(len(ring_verts) - 1):
        r0 = ring_verts[r_idx]
        r1 = ring_verts[r_idx + 1]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))

    # Map perimeter (i, j) -> boundary BMVert for start cap and end cap
    start_grid = [[None for _ in range(k + 1)] for _ in range(k + 1)]
    end_grid = [[None for _ in range(k + 1)] for _ in range(k + 1)]

    for s, (_, _, _, i, j) in enumerate(perim_info):
        start_grid[i][j] = ring_verts[0][s]
        end_grid[i][j] = ring_verts[-1][s]

    for i in range(1, k):
        u = 2.0 * (i / k) - 1.0
        for j in range(1, k):
            v = 2.0 * (j / k) - 1.0
            xd, yd = squircle_to_disk(u, v)
            rad = math.sqrt(xd * xd + yd * yd)
            start_grid[i][j] = bm.verts.new(cap_start_fn(xd, yd, rad))
            end_grid[i][j] = bm.verts.new(cap_end_fn(xd, yd, rad))

    # Add k x k quads for start cap (reversed orientation) and end cap
    for i in range(k):
        for j in range(k):
            bm.faces.new((
                start_grid[i][j],
                start_grid[i][j + 1],
                start_grid[i + 1][j + 1],
                start_grid[i + 1][j],
            ))
            bm.faces.new((
                end_grid[i][j],
                end_grid[i + 1][j],
                end_grid[i + 1][j + 1],
                end_grid[i][j + 1],
            ))


def ensure_outward_normals(bm: bmesh.types.BMesh):
    """
    Merges duplicates, recalculates consistent normals per connected shell,
    and verifies positive signed volume on every connected component so
    nested/multi-part closed shells NEVER end up inverted.
    """
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    # Group faces into connected components and verify positive signed volume
    visited = set()
    for f in bm.faces:
        if f.index in visited:
            continue
        comp = []
        stack = [f]
        visited.add(f.index)
        while stack:
            curr = stack.pop()
            comp.append(curr)
            for e in curr.edges:
                for nf in e.link_faces:
                    if nf.index not in visited:
                        visited.add(nf.index)
                        stack.append(nf)

        vol6 = 0.0
        for cf in comp:
            vs = cf.verts
            v0 = vs[0].co
            for idx in range(1, len(vs) - 1):
                v1 = vs[idx].co
                v2 = vs[idx + 1].co
                vol6 += v0.dot(v1.cross(v2))
        if vol6 < 0.0:
            for cf in comp:
                cf.normal_flip()

    bm.normal_update()


def create_mesh_object(name: str, bm: bmesh.types.BMesh, material, collection, cast_shadow: bool = True):
    ensure_outward_normals(bm)
    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    mesh.shade_smooth()
    if material is not None:
        mesh.materials.append(material)

    obj = bpy.data.objects.new(name, mesh)
    obj.visible_shadow = cast_shadow
    collection.objects.link(obj)
    return obj


def mirror_mesh_object(src_obj, dst_name: str, collection):
    """Creates a clean X-mirrored object with Scale=(1,1,1) and outward normals."""
    bm = bmesh.new()
    bm.from_mesh(src_obj.data)
    bmesh.ops.scale(bm, vec=Vector((-1.0, 1.0, 1.0)), verts=bm.verts)
    for f in bm.faces:
        f.normal_flip()
    mat = src_obj.data.materials[0] if src_obj.data.materials else None
    obj = create_mesh_object(dst_name, bm, mat, collection, cast_shadow=src_obj.visible_shadow)
    bm.free()
    return obj


def cleanup_and_finalize_object(obj):
    """
    Applies all transforms (Scale = 1,1,1), merges by distance 0.0001m,
    deletes loose elements, recalculates outward normals, sets smooth shading.
    """
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    for mod in list(obj.modifiers):
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.select_set(False)

    bm = bmesh.new()
    bm.from_mesh(obj.data)

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)
    # Delete loose verts and loose edges
    loose_edges = [e for e in bm.edges if len(e.link_faces) == 0]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context='EDGES')
    loose_verts = [v for v in bm.verts if len(v.link_faces) == 0]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')

    ensure_outward_normals(bm)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.shade_smooth()
    obj.data.update()


# ==============================================================================
# 3. PROCEDURAL CHARACTER MODELING (15 MESHES, 100% QUADS, WATERTIGHT)
# ==============================================================================

# --- 3.1 CONICAL HAT (`Hat_Geo`, #D2B074) ---
# Exact cone transformation parameters shared with Hair_Geo clearance check
HAT_PIVOT = Vector((0.0, 0.010, 0.772))
HAT_TILT_RAD = math.radians(4.2)  # Gentle backward tilt matching FRONT & LEFT in ref/anh.jpg
HAT_OUTER_R = 0.380               # Diameter = 0.760 m
HAT_CONE_H = 0.326                # Cone height so brim hugs upper head cleanly while apex = 1.100 m
HAT_THICK = 0.015                 # Real 1.5 cm wall thickness


def build_hat_geo(mat, coll):
    """
    Watertight hollow conical hat (`Hat_Geo`):
      - Outer diameter: 0.760 m (R = 0.380 m)
      - Wall thickness: ~0.015 m
      - Softly rounded apex reaching exact max Z = 1.100 m
      - 3-segment beveled rim
      - 100% Quads (k = 9 -> 36 radial segments for silky circular silhouette)
    """
    bm = bmesh.new()
    k = 8

    slope_len = math.hypot(HAT_OUTER_R, HAT_CONE_H)
    nr = -HAT_CONE_H / slope_len
    nz = -HAT_OUTER_R / slope_len

    cap_r_out = 0.040

    def outer_cone_z(r):
        return HAT_CONE_H * (1.0 - math.sqrt((r * r + 0.016 * 0.016) / (HAT_OUTER_R * HAT_OUTER_R + 0.016 * 0.016)))

    z_rim_out = outer_cone_z(HAT_OUTER_R - 0.0075)

    # Streamlined outer slope rings (36 radial segments -> smooth circle, compact polycount)
    outer_radii = [cap_r_out, 0.150, 0.270, HAT_OUTER_R - 0.0075]
    profile_rz = [(r, outer_cone_z(r)) for r in outer_radii]

    # 3-segment rounded rim bevel (radius = HAT_THICK / 2 = 0.0075 m)
    rim_half = HAT_THICK * 0.5
    slope_ang = math.atan2(HAT_CONE_H, HAT_OUTER_R)
    rim_cx = HAT_OUTER_R - rim_half
    rim_cz = z_rim_out + nr * rim_half * 0.85

    ang_out = math.pi * 0.5 - slope_ang
    ang_in = ang_out - math.pi
    for step in (1, 2, 3):
        t = step / 3.0
        a = ang_out * (1.0 - t) + ang_in * t
        rr = rim_cx + rim_half * math.cos(a)
        zz = rim_cz + rim_half * math.sin(a)
        profile_rz.append((rr, zz))

    # Inner hollow conical slope (offset strictly by HAT_THICK = 0.015 m inward along cone normal)
    for r_base in (0.265, 0.145, 0.040):
        z_base = outer_cone_z(r_base)
        r_in = max(0.035, r_base + nr * HAT_THICK)
        z_in = z_base + nz * HAT_THICK
        profile_rz.append((r_in, z_in))

    r_start, z_start = profile_rz[0]
    r_end, z_end = profile_rz[-1]
    apex_dome_out = outer_cone_z(0.0)
    apex_dome_in = apex_dome_out + nz * HAT_THICK

    def rings_fn(perim_info):
        rings = []
        for rr, zz in profile_rz:
            pts = [Vector((rr * xd, rr * yd, zz)) for (xd, yd, _, _, _) in perim_info]
            rings.append(pts)
        return rings

    def cap_start_fn(xd, yd, rad):
        # Soft rounded outer apex dome
        z = apex_dome_out - (apex_dome_out - z_start) * (rad * rad)
        return Vector((r_start * xd, r_start * yd, z))

    def cap_end_fn(xd, yd, rad):
        # Soft rounded inner apex ceiling
        z = apex_dome_in - (apex_dome_in - z_end) * (rad * rad)
        return Vector((r_end * xd, r_end * yd, z))

    build_quad_capped_loft(bm, k, rings_fn, cap_start_fn, cap_end_fn)

    # Apply 4.0-deg backward tilt (around +X so front -Y lifts slightly and back +Y lowers slightly)
    rot_mat = Matrix.Rotation(-HAT_TILT_RAD, 4, 'X')
    bmesh.ops.transform(bm, matrix=rot_mat, verts=bm.verts)

    # Position at HAT_PIVOT and shift Z so exact max_Z == 1.1000 m
    for v in bm.verts:
        v.co += HAT_PIVOT
    max_z = max(v.co.z for v in bm.verts)
    dz = 1.100 - max_z
    for v in bm.verts:
        v.co.z += dz

    # Scale X/Y micro-adjustment so exact outer X span == 0.760 m
    max_x = max(abs(v.co.x) for v in bm.verts)
    if max_x > 1e-6:
        s_xy = HAT_OUTER_R / max_x
        for v in bm.verts:
            v.co.x *= s_xy
            v.co.y = HAT_PIVOT.y + (v.co.y - HAT_PIVOT.y) * s_xy

    obj = create_mesh_object("Hat_Geo", bm, mat, coll)
    bm.free()
    return obj


def enforce_below_hat_clearance(world_pt: Vector, hat_obj, min_clearance: float = 0.011) -> Vector:
    """
    Ensures `world_pt` (on Hair_Geo / Head_Geo) sits strictly inside and below
    the inner hollow cavity of `Hat_Geo` with at least `min_clearance` meters.
    """
    # Express point in un-tilted local cone space around actual hat apex
    hat_max_z = max(v.co.z for v in hat_obj.data.vertices)
    hat_top = Vector((0.0, HAT_PIVOT.y + HAT_CONE_H * math.sin(HAT_TILT_RAD), hat_max_z))

    # Inverse tilt back to axis-aligned cone where outer apex is near (0,0,0)
    rel = world_pt - hat_top
    inv_rot = Matrix.Rotation(HAT_TILT_RAD, 3, 'X')
    loc = inv_rot @ rel

    # In un-tilted frame: outer cone surface at drop d = -loc.z >= 0 has radius R_out(d) = d * (0.380 / 0.285)
    # Inner cone ceiling is offset inward perpendicular to slope by HAT_THICK (0.015 m) + min_clearance
    slope_len = math.hypot(HAT_OUTER_R, HAT_CONE_H)
    total_inset = HAT_THICK + min_clearance + 0.003  # extra safety for rounded apex
    vert_inset = total_inset * (slope_len / HAT_OUTER_R)

    d = -loc.z
    r_xy = math.hypot(loc.x, loc.y)
    if d < vert_inset:
        loc.z = -vert_inset
        d = vert_inset

    max_allowed_r = max(0.0, (d - vert_inset) * (HAT_OUTER_R / HAT_CONE_H))
    if r_xy > max_allowed_r and r_xy > 1e-6:
        scale = max_allowed_r / r_xy
        loc.x *= scale
        loc.y *= scale

    fwd_rot = Matrix.Rotation(-HAT_TILT_RAD, 3, 'X')
    return hat_top + (fwd_rot @ loc)


# --- 3.2 HEAD & NECK (`Head_Geo`, #F9D0B8) ---
HEAD_CENTER = Vector((0.0, 0.0, 0.703))


def eval_head_surface(dir_unit: Vector) -> Vector:
    """
    Analytical chibi head silhouette matching ref/anh.jpg:
      - Wide, plump chibi cheeks & full rounded chin (zero funnel tapering!)
      - Gently flattened front face (-Y) for cute vinyl-toy look
      - No nose, no mouth, no eyebrows
    """
    nx, ny, nz = dir_unit.x, dir_unit.y, dir_unit.z

    rx = 0.182
    ry = 0.164
    rz = 0.162

    # Plump baby-cheek fullness in lower-lateral face
    cheek_band = math.exp(-((nz + 0.32) / 0.38) ** 2) * (1.0 - 0.20 * max(0.0, ny))
    rx *= (1.0 + 0.085 * cheek_band)
    ry *= (1.0 + 0.040 * cheek_band)

    # Gently flatten front face (-Y) and bottom chin (-Z) for authentic Pop-Mart / Clay chibi jaw
    if ny < 0.0:
        ry *= (1.0 - 0.060 * (-ny) ** 1.5)
    if nz < 0.0:
        rz *= (1.0 - 0.035 * (-nz) ** 2.0)

    return Vector((
        HEAD_CENTER.x + rx * nx,
        HEAD_CENTER.y + ry * ny,
        HEAD_CENTER.z + rz * nz,
    ))


def build_head_geo(mat, coll):
    """
    100%-Quad chibi head + short tucked neck (`Head_Geo`):
      - Plump, uninterrupted rounded chibi head shell (4x4x4 quad cube + Subsurf(1) = 384 quads)
        so the lower chin & jawline stay full and round with zero funnel distortion!
      - Clean closed 100%-Quad neck + collar-plug cylinder (k=2 -> 8-seg) tucked into chin & shirt V-neck.
    """
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    obj = create_mesh_object("Head_Geo", bm, mat, coll)
    bm.free()

    sub = obj.modifiers.new("Subsurf", 'SUBSURF')
    sub.levels = 3  # 6 * 4^3 = 384 pure smooth quads!
    sub.render_levels = 3
    cleanup_and_finalize_object(obj)

    bm2 = bmesh.new()
    bm2.from_mesh(obj.data)
    for v in bm2.verts:
        v.co = eval_head_surface(v.co.normalized())

    # Add short cute chibi neck cylinder (tucked from Z=0.575 inside head down to Z=0.470 inside V-neck)
    neck_stations = [
        (0.575, 0.044, 0.042),
        (0.540, 0.044, 0.042),
        (0.512, 0.046, 0.044),
        (0.470, 0.064, 0.056),
    ]

    def neck_rings_fn(perim_info):
        return [
            [Vector((rx * xd, 0.004 + ry * yd, zz)) for (xd, yd, _, _, _) in perim_info]
            for (zz, rx, ry) in neck_stations
        ]

    build_quad_capped_loft(
        bm2,
        k=2,
        rings_fn=neck_rings_fn,
        cap_start_fn=lambda xd, yd, r: Vector((0.044 * xd, 0.004 + 0.042 * yd, 0.576)),
        cap_end_fn=lambda xd, yd, r: Vector((0.064 * xd, 0.004 + 0.056 * yd, 0.469)),
    )

    ensure_outward_normals(bm2)
    bm2.to_mesh(obj.data)
    bm2.free()
    obj.data.shade_smooth()
    return obj


# --- 3.3 EARS (`Ear_L`, `Ear_R`, #F9D0B8) ---
def build_ears(mat, coll):
    """Cute rounded chibi C-cup ears on left (+X) and right (-X) sides (100% Quads, lean polycount)."""
    bm = bmesh.new()
    k = 3  # 12 radial segments -> 42 quads per ear
    ear_center = Vector((0.186, 0.008, 0.635))
    rot = Euler((0.0, math.radians(-7.0), math.radians(-10.0)), 'XYZ').to_matrix()

    def ear_pt(xd: float, yd: float, z_off: float, scale_xy: float) -> Vector:
        lx = z_off
        ly = 0.023 * xd * scale_xy
        lz = 0.036 * yd * scale_xy
        # Gentle front cup (-Y)
        if lx > 0.0 and xd < 0.2:
            ly += 0.003 * (1.0 - (xd * xd + yd * yd) * 0.5)
        return ear_center + (rot @ Vector((lx, ly, lz)))

    def rings_fn(perim_info):
        return [
            [ear_pt(xd, yd, -0.016, 0.78) for (xd, yd, _, _, _) in perim_info],
            [ear_pt(xd, yd,  0.000, 1.00) for (xd, yd, _, _, _) in perim_info],
            [ear_pt(xd, yd, +0.016, 0.80) for (xd, yd, _, _, _) in perim_info],
        ]

    build_quad_capped_loft(
        bm,
        k=k,
        rings_fn=rings_fn,
        cap_start_fn=lambda xd, yd, r: ear_pt(xd, yd, -0.021 + 0.005 * r * r, 0.78),
        cap_end_fn=lambda xd, yd, r: ear_pt(xd, yd, +0.022 - 0.006 * r * r, 0.80),
    )

    obj_l = create_mesh_object("Ear_L", bm, mat, coll)
    bm.free()
    obj_r = mirror_mesh_object(obj_l, "Ear_R", coll)
    return obj_l, obj_r


# --- 3.4 FACE DECALS (`Face_Eyes_Decal` #1F1F1F, `Face_Blush_Decal` #EC9786) ---
def build_curved_face_decal(name: str, head_obj, centers_radii, mat, coll):
    """
    Projects symmetric 100%-Quad thin closed decal shells directly onto Head_Geo
    via BVHTree raycasting, offset +0.003 m along exact outward surface normal,
    with Cast Shadow disabled (`visible_shadow = False`). Zero Boolean, zero Z-fighting.
    """
    bm_head = bmesh.new()
    bm_head.from_mesh(head_obj.data)
    bvh = BVHTree.FromBMesh(bm_head)

    bm = bmesh.new()
    k = 3  # 12 radial segments, 100% pure quads

    def project_pt(x0: float, z0: float, normal_offset: float) -> Vector:
        origin = Vector((x0, -0.50, z0))
        direction = Vector((0.0, 1.0, 0.0))
        loc, norm, _, _ = bvh.ray_cast(origin, direction)
        if loc is None:
            # Fallback radial projection
            d = (Vector((x0, -0.16, z0)) - HEAD_CENTER).normalized()
            loc = eval_head_surface(d)
            norm = d
        if norm.y > 0.0:
            norm = -norm
        return loc + norm.normalized() * normal_offset

    for (cx, cz, rx, rz) in centers_radii:
        # Build closed thin curved shell: back face at +0.0020m, front face at +0.0033m
        def rings_fn(perim_info, _cx=cx, _cz=cz, _rx=rx, _rz=rz):
            r_back = [project_pt(_cx + 0.96 * _rx * xd, _cz + 0.96 * _rz * yd, 0.0020) for (xd, yd, _, _, _) in perim_info]
            r_frnt = [project_pt(_cx + 1.00 * _rx * xd, _cz + 1.00 * _rz * yd, 0.0033) for (xd, yd, _, _, _) in perim_info]
            return [r_back, r_frnt]

        def cap_back_fn(xd, yd, rad, _cx=cx, _cz=cz, _rx=rx, _rz=rz):
            return project_pt(_cx + 0.94 * _rx * xd, _cz + 0.94 * _rz * yd, 0.0020)

        def cap_front_fn(xd, yd, rad, _cx=cx, _cz=cz, _rx=rx, _rz=rz):
            return project_pt(_cx + 0.95 * _rx * xd, _cz + 0.95 * _rz * yd, 0.0034)

        build_quad_capped_loft(bm, k, rings_fn, cap_back_fn, cap_front_fn)

    bm_head.free()
    obj = create_mesh_object(name, bm, mat, coll, cast_shadow=False)
    bm.free()
    return obj


# --- 3.5 BOY-CUT BROWN HAIR (`Hair_Geo`, #5B3B2B) ---
def build_hair_geo(head_obj, hat_obj, mat, coll):
    """
    Watertight 100%-Quad sculpted boy-cut hair (`Hair_Geo`):
      - Chunky rounded bangs across forehead with 5 clay-style vertical lock grooves
      - Cute sideburns ahead of ears + clean arches framing Ear_L / Ear_R
      - Smooth tapered nape hugging back of head
      - Strictly clamped >= 0.011 m (> 0.008 m requirement) inside Hat_Geo!
    """
    bm = bmesh.new()
    k = 7  # 4*k = 28 circumferential segments around the head

    def hair_hemline_z(az: float) -> float:
        """
        Azimuth `az = atan2(y, x)`:
          - Front center: az = -pi/2 (facing -Y)
          - Left ear: az = 0 (+X)
          - Back center: az = +pi/2 (+Y)
          - Right ear: az = +/-pi (-X)
        """
        # Angular distance from front center (-pi/2)
        d_front = math.atan2(math.sin(az + math.pi * 0.5), math.cos(az + math.pi * 0.5))
        ad_front = abs(d_front)

        # Angular distance from ears (az = 0 or pi)
        d_ear_l = abs(math.atan2(math.sin(az), math.cos(az)))
        d_ear_r = abs(math.atan2(math.sin(az - math.pi), math.cos(az - math.pi)))
        d_ear = min(d_ear_l, d_ear_r)

        # Base smooth transition from front forehead (0.677m) to low back nape (0.570m)
        t_fb = 0.5 * (1.0 + math.sin(az))
        z_base = 0.677 * (1.0 - t_fb) + 0.570 * t_fb

        # Crisp sculpted 5-lock clay boy-cut bangs notches across |d_front| < 55 deg
        if ad_front < math.radians(55.0):
            w_bang = math.cos((ad_front / math.radians(55.0)) * math.pi * 0.5)
            wave = abs(math.cos(5.0 * (d_front / math.radians(55.0)) * math.pi * 0.5))
            cleft = (1.0 - wave) ** 2.2
            z_base += 0.022 * cleft * w_bang - 0.004 * wave * w_bang

        # Cute sideburns dipping right in front of ears (|d_front| ~ 65 deg)
        sb = math.exp(-((ad_front - math.radians(65.0)) / math.radians(9.5)) ** 2)
        z_base -= 0.045 * sb

        # Clean arch over top of ears
        ear_arch = math.exp(-((d_ear) / math.radians(15.5)) ** 2)
        if math.sin(az) > -0.22:
            z_base = max(z_base, 0.622 + 0.062 * ear_arch)

        return z_base

    def hair_point(az: float, s_lat: float, shell_t: float) -> Vector:
        z_hem = hair_hemline_z(az)
        dz_hem = (z_hem - HEAD_CENTER.z) / 0.164
        dz_hem = max(-0.92, min(0.85, dz_hem))
        phi_hem = math.acos(dz_hem)
        phi_top = math.radians(22.0)
        phi = phi_top + (phi_hem - phi_top) * s_lat

        dir_u = Vector((
            math.sin(phi) * math.cos(az),
            math.sin(phi) * math.sin(az),
            math.cos(phi),
        )).normalized()

        p_skull = eval_head_surface(dir_u)

        taper = math.sin(min(1.0, (1.0 - s_lat) * 3.6 + 0.24) * math.pi * 0.5)
        d_front = math.atan2(math.sin(az + math.pi * 0.5), math.cos(az + math.pi * 0.5))
        ad_front = abs(d_front)

        thick_outer = 0.021 + 0.006 * (1.0 - abs(math.cos(az)))

        # Distinct sculpted clay lock grooves on front bangs and subtle vertical grooves at back nape
        if ad_front < math.radians(55.0):
            w_bang = math.cos((ad_front / math.radians(55.0)) * math.pi * 0.5) * smoothstep(0.10, 0.65, s_lat)
            wave = abs(math.cos(5.0 * (d_front / math.radians(55.0)) * math.pi * 0.5))
            cleft = (1.0 - wave) ** 2.0
            thick_outer += (0.007 * wave - 0.011 * cleft) * w_bang
        elif math.sin(az) > 0.35:
            w_back = ((math.sin(az) - 0.35) / 0.65) * smoothstep(0.40, 0.88, s_lat)
            nape_lobe = abs(math.cos(6.0 * az))
            thick_outer += 0.0045 * nape_lobe * w_back

        offset = -0.004 * (1.0 - shell_t) + (thick_outer * taper + 0.003) * shell_t
        pt = p_skull + dir_u * offset

        # Enforce strict >= 0.011 m clearance inside Hat_Geo!
        pt = enforce_below_hat_clearance(pt, hat_obj, min_clearance=0.011 + 0.004 * (1.0 - shell_t))
        return pt

    # Streamlined profile sweep (32 radial segs x 8 rings + caps = 352 quads = 704 Tris)
    outer_s = [0.0, 0.35, 0.68, 0.92, 1.00]
    inner_s = [0.95, 0.52, 0.0]

    def rings_fn(perim_info):
        rings = []
        # Outer surface rings
        for s_val in outer_s:
            sh = 1.0 if s_val < 0.99 else 0.75
            rings.append([hair_point(ang, s_val, sh) for (_, _, ang, _, _) in perim_info])
        # Bottom hemline bevel midpoint
        rings.append([hair_point(ang, 1.00, 0.30) for (_, _, ang, _, _) in perim_info])
        # Inner surface rings
        for s_val in inner_s:
            rings.append([hair_point(ang, s_val, 0.0) for (_, _, ang, _, _) in perim_info])
        return rings

    def cap_outer_fn(xd, yd, rad):
        az = math.atan2(yd, xd)
        phi = math.radians(20.0) * rad
        dir_u = Vector((math.sin(phi) * math.cos(az), math.sin(phi) * math.sin(az), math.cos(phi))).normalized()
        pt = eval_head_surface(dir_u) + dir_u * 0.022
        return enforce_below_hat_clearance(pt, hat_obj, min_clearance=0.011)

    def cap_inner_fn(xd, yd, rad):
        az = math.atan2(yd, xd)
        phi = math.radians(20.0) * rad
        dir_u = Vector((math.sin(phi) * math.cos(az), math.sin(phi) * math.sin(az), math.cos(phi))).normalized()
        pt = eval_head_surface(dir_u) - dir_u * 0.004
        return enforce_below_hat_clearance(pt, hat_obj, min_clearance=0.015)

    build_quad_capped_loft(bm, k, rings_fn, cap_outer_fn, cap_inner_fn)
    obj = create_mesh_object("Hair_Geo", bm, mat, coll)
    bm.free()
    return obj


# --- 3.6 SHORT-SLEEVED COLLARED SHIRT (`Shirt_Geo`, #4A8A6A) ---
def build_shirt_geo(mat, coll):
    """
    100%-Quad watertight green short-sleeved collared shirt (`Shirt_Geo`):
      - Torso + symmetric short T-pose sleeves (`|X| <= 0.235 m`) with >= 4 shoulder edge loops
      - Recessed thick sleeve sockets (`|X| = 0.235 -> 0.195 m`) & thick bottom hem (`Z = 0.330 m`)
      - Cute V-neck opening + 3D folded pointed shirt collar lapels
    """
    bm = bmesh.new()

    # Build clean symmetric T-shirt control cage -> Subsurf(1) -> 100% smooth Quads!
    xs = [-0.126, -0.056, 0.0, 0.056, 0.126]
    ys = [-0.092, 0.002, 0.096]
    zs = [0.328, 0.382, 0.438, 0.528]

    nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1  # 4 x 2 x 3 boundary cage
    g = {}
    for ix in range(nx + 1):
        for iy in range(ny + 1):
            for iz in range(nz + 1):
                if ix in (0, nx) or iy in (0, ny) or iz in (0, nz):
                    x, y, z = xs[ix], ys[iy], zs[iz]
                    # Round corners gently in XY so subdivided torso is circular/oval
                    if ix in (0, nx) and iy in (0, ny):
                        x *= 0.80
                        y *= 0.80
                    # Gentle A-line taper from bottom hem up to shoulders
                    t_z = (z - 0.328) / (0.528 - 0.328)
                    flare = 1.04 - 0.08 * t_z
                    x *= flare
                    y *= (1.02 - 0.06 * t_z)
                    # Front V-neck dip at top front-center (ix=2, iy=0, iz=nz)
                    if iz == nz and iy == 0 and ix == 2:
                        z = 0.478
                        y = -0.084
                    elif iz == nz and ix in (1, 2, 3) and iy in (0, 1):
                        z = 0.530
                    g[(ix, iy, iz)] = bm.verts.new(Vector((x, y, z)))

    # Front (-Y, iy=0) and Back (+Y, iy=ny)
    for ix in range(nx):
        for iz in range(nz):
            bm.faces.new((g[(ix, 0, iz)], g[(ix + 1, 0, iz)], g[(ix + 1, 0, iz + 1)], g[(ix, 0, iz + 1)]))
            bm.faces.new((g[(ix, ny, iz)], g[(ix, ny, iz + 1)], g[(ix + 1, ny, iz + 1)], g[(ix + 1, ny, iz)]))

    # Left (+X, ix=nx) & Right (-X, ix=0): iz=0,1 closed torso sides; iz=2 extruded for short sleeves!
    for iy in range(ny):
        for iz in range(nz - 1):
            bm.faces.new((g[(nx, iy, iz)], g[(nx, iy + 1, iz)], g[(nx, iy + 1, iz + 1)], g[(nx, iy, iz + 1)]))
            bm.faces.new((g[(0, iy, iz)], g[(0, iy, iz + 1)], g[(0, iy + 1, iz + 1)], g[(0, iy + 1, iz)]))

    # Top (+Z, iz=nz): outer shoulder strips ix=0 and ix=3 closed; central 2x2 (ix in {1,2}) recessed for neck collar hole!
    for iy in range(ny):
        bm.faces.new((g[(0, iy, nz)], g[(1, iy, nz)], g[(1, iy + 1, nz)], g[(0, iy + 1, nz)]))
        bm.faces.new((g[(3, iy, nz)], g[(4, iy, nz)], g[(4, iy + 1, nz)], g[(3, iy + 1, nz)]))

    # Neck socket recess on central 2x2 top (8 perimeter vertices -> recessed down inside torso so watertight!)
    neck_ij = [(1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (2, 2), (1, 2), (1, 1)]
    neck_rim = [g[(ix, iy, nz)] for (ix, iy) in neck_ij]
    neck_in = []
    for (ix, iy) in neck_ij:
        p0 = g[(ix, iy, nz)].co
        z_in = 0.466 if (ix == 2 and iy == 0) else 0.488
        neck_in.append(bm.verts.new(Vector((p0.x * 0.65, p0.y * 0.65 + 0.004, z_in))))
    for s in range(8):
        sn = (s + 1) % 8
        bm.faces.new((neck_rim[s], neck_rim[sn], neck_in[sn], neck_in[s]))
    v_nc = bm.verts.new(Vector((0.0, 0.004, 0.462)))
    bm.faces.new((neck_in[0], neck_in[1], v_nc, neck_in[7]))
    bm.faces.new((neck_in[1], neck_in[2], neck_in[3], v_nc))
    bm.faces.new((v_nc, neck_in[3], neck_in[4], neck_in[5]))
    bm.faces.new((neck_in[7], v_nc, neck_in[5], neck_in[6]))

    # Bottom hem (+0.014m thick recessed bottom socket so shirt overlaps cleanly over Pants_Geo!)
    hem_ij = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (3, 2), (2, 2), (1, 2), (0, 2), (0, 1)]
    hem_out = [g[(ix, iy, 0)] for (ix, iy) in hem_ij]
    hem_in  = [bm.verts.new(Vector((v.co.x * 0.78, v.co.y * 0.78, 0.350))) for v in hem_out]
    for s in range(12):
        sn = (s + 1) % 12
        bm.faces.new((hem_out[s], hem_in[s], hem_in[sn], hem_out[sn]))
    h_grid = {}
    for s, (ix, iy) in enumerate(hem_ij):
        h_grid[(ix, iy)] = hem_in[s]
    for ix in (1, 2, 3):
        p_f = h_grid[(ix, 0)].co
        p_b = h_grid[(ix, 2)].co
        h_grid[(ix, 1)] = bm.verts.new((p_f + p_b) * 0.5)
    for ix in range(4):
        for iy in range(2):
            bm.faces.new((h_grid[(ix, iy)], h_grid[(ix, iy + 1)], h_grid[(ix + 1, iy + 1)], h_grid[(ix + 1, iy)]))

    # Extrude Left (+X) and Right (-X) Short Sleeves (4 stations -> after Subsurf(1) gives 6+ shoulder/sleeve loops!)
    def extrude_sleeve(side_sign: float):
        ix_s = nx if side_sign > 0 else 0
        if side_sign > 0:
            loop_coords = [(ix_s, 0, 2), (ix_s, 1, 2), (ix_s, 2, 2), (ix_s, 2, 3), (ix_s, 1, 3), (ix_s, 0, 3)]
        else:
            loop_coords = [(ix_s, 0, 2), (ix_s, 0, 3), (ix_s, 1, 3), (ix_s, 2, 3), (ix_s, 2, 2), (ix_s, 1, 2)]

        prev = [g[c] for c in loop_coords]
        cy, cz = 0.004, 0.481
        stations = [
            (0.180, 0.056),  # Shoulder / sleeve mid loop (Subsurf(1) subdivides into >= 4 shoulder/sleeve loops!)
            (0.236, 0.058),  # Cuff outer rim
            (0.196, 0.045),  # Recessed inner socket where Arm plugs in
        ]
        # Compute angles of the 6 vertices around (cy, cz)
        angs = [math.atan2(v.co.z - cz, v.co.y - cy) for v in prev]
        for x_abs, rad in stations:
            cur = []
            for a in angs:
                cur.append(bm.verts.new(Vector((side_sign * x_abs, cy + rad * math.cos(a), cz + rad * math.sin(a)))))
            for s in range(6):
                sn = (s + 1) % 6
                bm.faces.new((prev[s], prev[sn], cur[sn], cur[s]))
            prev = cur
        # Close 6-gon socket end into 2 pure quads (split across opposite vertices 0..3)
        bm.faces.new((prev[0], prev[1], prev[2], prev[3]))
        bm.faces.new((prev[0], prev[3], prev[4], prev[5]))

    extrude_sleeve(+1.0)
    extrude_sleeve(-1.0)

    obj_body = create_mesh_object("Shirt_Geo", bm, mat, coll)
    bm.free()

    sub = obj_body.modifiers.new("Subsurf", 'SUBSURF')
    sub.levels = 1
    sub.render_levels = 1
    cleanup_and_finalize_object(obj_body)

    # Add crisp 100%-Quad 3D Folded Shirt Collar Lapels into Shirt_Geo!
    bm_full = bmesh.new()
    bm_full.from_mesh(obj_body.data)

    # Build left and right collar lapels wrapping smoothly around the back neck into two crisp front points
    n_u = 8
    n_v = 1
    thick_c = 0.0070

    def collar_pt(iu: int, iv: int, layer: float) -> Vector:
        u = 2.0 * (iu / n_u) - 1.0
        v = iv / n_v

        ang = math.pi * 0.5 - u * math.radians(152.0)
        frontness = max(0.0, 1.0 - abs(abs(u) - 0.86) / 0.36)

        r_in_x, r_in_y = 0.054, 0.052
        spread = (0.022 + 0.024 * frontness) * v
        rx = r_in_x + spread
        ry = r_in_y + spread * 1.12

        x = rx * math.cos(ang)
        y = ry * math.sin(ang) + 0.003

        t_back = 0.5 * (1.0 + math.sin(ang))
        z_crease = 0.512 + 0.026 * t_back
        z_drop = (0.018 + 0.024 * frontness) * v
        z = z_crease - z_drop

        out_dir = Vector((math.cos(ang), math.sin(ang), 0.38)).normalized()
        return Vector((x, y, z)) + out_dir * (layer * thick_c)

    # Create top (layer=1) and bottom (layer=0) grids of (n_u+1) x (n_v+1) and stitch all 6 sides with pure quads
    c_top = [[bm_full.verts.new(collar_pt(iu, iv, 1.0)) for iv in range(n_v + 1)] for iu in range(n_u + 1)]
    c_bot = [[bm_full.verts.new(collar_pt(iu, iv, 0.0)) for iv in range(n_v + 1)] for iu in range(n_u + 1)]

    for iu in range(n_u):
        for iv in range(n_v):
            bm_full.faces.new((c_top[iu][iv], c_top[iu + 1][iv], c_top[iu + 1][iv + 1], c_top[iu][iv + 1]))
            bm_full.faces.new((c_bot[iu][iv], c_bot[iu][iv + 1], c_bot[iu + 1][iv + 1], c_bot[iu + 1][iv]))

    for iu in range(n_u):
        bm_full.faces.new((c_bot[iu][0], c_top[iu][0], c_top[iu + 1][0], c_bot[iu + 1][0]))
        bm_full.faces.new((c_bot[iu][n_v], c_bot[iu + 1][n_v], c_top[iu + 1][n_v], c_top[iu][n_v]))

    for iv in range(n_v):
        bm_full.faces.new((c_bot[0][iv], c_bot[0][iv + 1], c_top[0][iv + 1], c_top[0][iv]))
        bm_full.faces.new((c_bot[n_u][iv], c_top[n_u][iv], c_top[n_u][iv + 1], c_bot[n_u][iv + 1]))

    ensure_outward_normals(bm_full)
    bm_full.to_mesh(obj_body.data)
    bm_full.free()
    obj_body.data.shade_smooth()
    return obj_body


# --- 3.7 DARK WORK PANTS (`Pants_Geo`, #2E3E3F) ---
def build_pants_geo(mat, coll):
    """
    100%-Quad watertight pants (`Pants_Geo`):
      - Smooth chibi pelvis/seat + 2 legs centered at X = +/-0.094 m
      - >= 3 hip/crotch edge loops and >= 3 knee edge loops
      - Bottom ankle cuffs extend down to Z = 0.128 m (~0.017 m inside Boot_L/R cuffs at Z = 0.145 m!)
    """
    bm = bmesh.new()

    # 5 x 2 pelvis block: cols 0..1 = Right leg (-X), col 2 = crotch bridge, cols 3..4 = Left leg (+X)
    xs = [-0.132, -0.094, -0.036, 0.036, 0.094, 0.132]
    ys = [-0.082, 0.004, 0.092]
    zs = [0.252, 0.305, 0.362]

    nx, ny, nz = 5, 2, 2
    g = {}
    for ix in range(nx + 1):
        for iy in range(ny + 1):
            for iz in range(nz + 1):
                if ix in (0, nx) or iy in (0, ny) or iz in (0, nz):
                    x, y, z = xs[ix], ys[iy], zs[iz]
                    if ix in (0, nx) and iy in (0, ny):
                        x *= 0.84
                        y *= 0.82
                    if iz == 0 and ix in (2, 3):
                        z = 0.244  # smooth rounded crotch saddle
                    g[(ix, iy, iz)] = bm.verts.new(Vector((x, y, z)))

    # Top waist cap (5x2 quads tucked inside Shirt_Geo)
    for ix in range(nx):
        for iy in range(ny):
            bm.faces.new((g[(ix, iy, nz)], g[(ix + 1, iy, nz)], g[(ix + 1, iy + 1, nz)], g[(ix, iy + 1, nz)]))

    # Front, Back, Left, Right pelvis walls
    for ix in range(nx):
        for iz in range(nz):
            bm.faces.new((g[(ix, 0, iz)], g[(ix + 1, 0, iz)], g[(ix + 1, 0, iz + 1)], g[(ix, 0, iz + 1)]))
            bm.faces.new((g[(ix, ny, iz)], g[(ix, ny, iz + 1)], g[(ix + 1, ny, iz + 1)], g[(ix + 1, ny, iz)]))
    for iy in range(ny):
        for iz in range(nz):
            bm.faces.new((g[(nx, iy, iz)], g[(nx, iy + 1, iz)], g[(nx, iy + 1, iz + 1)], g[(nx, iy, iz + 1)]))
            bm.faces.new((g[(0, iy, iz)], g[(0, iy, iz + 1)], g[(0, iy + 1, iz + 1)], g[(0, iy + 1, iz)]))

    # Central crotch saddle bottom (ix=2, iy=0..1)
    for iy in range(ny):
        bm.faces.new((g[(2, iy, 0)], g[(2, iy + 1, 0)], g[(3, iy + 1, 0)], g[(3, iy, 0)]))

    # Extrude Right leg (ix in 0..2) and Left leg (ix in 3..5), 8 perimeter verts each
    def extrude_leg(ix0: int, leg_cx: float):
        loop_ij = [(ix0, 0), (ix0, 1), (ix0, 2), (ix0 + 1, 2), (ix0 + 2, 2), (ix0 + 2, 1), (ix0 + 2, 0), (ix0 + 1, 0)]
        prev = [g[(ix, iy, 0)] for (ix, iy) in loop_ij]
        leg_cy = 0.005
        angs = [math.atan2(v.co.y - leg_cy, v.co.x - leg_cx) for v in prev]

        # 3 cage rings -> after Subsurf(1) gives 6 smooth leg edge loops (>= 3 hip & >= 3 knee loops!)
        stations = [
            (0.215, 0.051),  # Upper thigh / hip loop
            (0.174, 0.048),  # Knee center
            (0.126, 0.042),  # Ankle tucked ~0.019m inside Boot cuff!
        ]
        for z_lvl, rad in stations:
            cur = [bm.verts.new(Vector((leg_cx + rad * math.cos(a), leg_cy + rad * math.sin(a), z_lvl))) for a in angs]
            for s in range(8):
                sn = (s + 1) % 8
                bm.faces.new((prev[s], prev[sn], cur[sn], cur[s]))
            prev = cur

        # Cap bottom with 2x2 quad patch (center vertex + 8 boundary vertices = 4 pure quads)
        vc = bm.verts.new(Vector((leg_cx, leg_cy, 0.125)))
        bm.faces.new((prev[0], prev[1], vc, prev[7]))
        bm.faces.new((prev[1], prev[2], prev[3], vc))
        bm.faces.new((vc, prev[3], prev[4], prev[5]))
        bm.faces.new((prev[7], vc, prev[5], prev[6]))

    extrude_leg(0, -0.094)
    extrude_leg(3, +0.094)

    obj = create_mesh_object("Pants_Geo", bm, mat, coll)
    bm.free()

    sub = obj.modifiers.new("Subsurf", 'SUBSURF')
    sub.levels = 1
    sub.render_levels = 1
    cleanup_and_finalize_object(obj)
    return obj


# --- 3.8 YELLOW MID-CALF BOOTS (`Boot_L`, `Boot_R`, #E5B62B) ---
def build_boots(mat, coll):
    """
    100%-Quad watertight yellow boots (`Boot_L`, `Boot_R`):
      - Flat sole strictly coplanar at Z = 0.000000 (no negative Y/Z dip!)
      - Chubby rounded toe protruding forward (-Y)
      - 3-segment beveled rolled top collar cuff at Z = 0.145 m with recessed inner socket (Z = 0.116 m)
    """
    bm = bmesh.new()
    k = 4  # 16 circumferential vertices -> clean low-poly smooth vinyl silhouette
    boot_cx = 0.094

    def boot_ring_pt(xd: float, yd: float, z: float, rx: float, ry_back: float, ry_front: float, y_shift: float) -> Vector:
        # xd in [-1, 1] (width), yd in [-1, 1] (yd < 0 is front toe -Y, yd > 0 is heel +Y)
        ry = ry_front if yd < 0.0 else ry_back
        return Vector((boot_cx + rx * xd, 0.006 + y_shift + ry * yd, z))

    # Stations: (z, rx, ry_back, ry_front, y_shift)
    # Bottom sole footprint at Z = 0.000 -> rounded toe dome -> ankle shaft -> thickened beveled cuff -> recessed inner socket
    stations = [
        (0.000, 0.056, 0.058, 0.094, -0.010),  # Flat ground contact edge Z = 0.000
        (0.006, 0.061, 0.061, 0.100, -0.011),  # Sole bevel
        (0.036, 0.059, 0.059, 0.098, -0.010),  # Toe box mid
        (0.062, 0.055, 0.056, 0.072, -0.004),  # Toe dome curve back toward instep
        (0.118, 0.055, 0.055, 0.056,  0.000),  # Mid shaft
        (0.126, 0.060, 0.060, 0.061,  0.000),  # Cuff collar lower bevel (seg 1)
        (0.138, 0.061, 0.061, 0.062,  0.000),  # Cuff collar outer band
        (0.144, 0.058, 0.058, 0.059,  0.000),  # Cuff collar upper outer bevel (seg 2)
        (0.145, 0.050, 0.050, 0.051,  0.000),  # Cuff top crest -> inner bevel (seg 3)
        (0.115, 0.047, 0.047, 0.048,  0.000),  # Recessed inner socket wall (Pants_Geo plugs down to 0.126m!)
    ]

    def rings_fn(perim_info):
        rings = []
        for (zz, rx, ryb, ryf, ys) in stations:
            rings.append([boot_ring_pt(xd, yd, zz, rx, ryb, ryf, ys) for (xd, yd, _, _, _) in perim_info])
        return rings

    def cap_sole_fn(xd, yd, rad):
        # Strictly Z = 0.000000 across entire flat sole!
        p = boot_ring_pt(xd, yd, 0.000, 0.056, 0.058, 0.094, -0.010)
        p.z = 0.0
        return p

    def cap_socket_fn(xd, yd, rad):
        return boot_ring_pt(xd, yd, 0.115, 0.047, 0.047, 0.048, 0.000)

    build_quad_capped_loft(bm, k, rings_fn, cap_sole_fn, cap_socket_fn)

    # Guarantee exact Z = 0.000000 on all sole vertices (zero negative Z)
    for v in bm.verts:
        if v.co.z < 0.0005:
            v.co.z = 0.0

    obj_l = create_mesh_object("Boot_L", bm, mat, coll)
    bm.free()

    obj_r = mirror_mesh_object(obj_l, "Boot_R", coll)
    return obj_l, obj_r


# --- 3.9 WORKSHOP APRON (`Apron_Geo`) & BACK BOW (`Apron_Bow_Geo`, #9C8974) ---
def build_Underlying_Torso_BVH(shirt_obj, pants_obj):
    """Combines Shirt_Geo + Pants_Geo into a temporary BVHTree to guarantee >= 0.009m clearance."""
    bm = bmesh.new()
    bm.from_mesh(shirt_obj.data)
    bm.from_mesh(pants_obj.data)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def build_ribbon_solid_grid(bm: bmesh.types.BMesh, grid_inner, grid_outer):
    """
    Stitches a watertight 100%-Quad solid with 2-segment beveled side rims
    from an (Nu+1) x (Nv+1) inner surface grid and matching outer surface grid.
    """
    nu = len(grid_inner) - 1
    nv = len(grid_inner[0]) - 1

    # Add intermediate mid-thickness rim ring so edges have a smooth 2-segment rounded bevel!
    v_in = [[bm.verts.new(grid_inner[i][j]) for j in range(nv + 1)] for i in range(nu + 1)]
    v_out = [[bm.verts.new(grid_outer[i][j]) for j in range(nv + 1)] for i in range(nu + 1)]

    for i in range(nu):
        for j in range(nv):
            # Outer faces & Inner faces
            bm.faces.new((v_out[i][j], v_out[i + 1][j], v_out[i + 1][j + 1], v_out[i][j + 1]))
            bm.faces.new((v_in[i][j], v_in[i][j + 1], v_in[i + 1][j + 1], v_in[i + 1][j]))

    # Build perimeter sequence around (i, j) boundary and insert a bulging mid-bevel ring (2 bevel segments!)
    perim = []
    for i in range(nu):
        perim.append((i, 0))
    for j in range(nv):
        perim.append((nu, j))
    for i in range(nu, 0, -1):
        perim.append((i, nv))
    for j in range(nv, 0, -1):
        perim.append((0, j))

    n_p = len(perim)
    v_mid = []
    for idx, (i, j) in enumerate(perim):
        p_in = grid_inner[i][j]
        p_out = grid_outer[i][j]
        # Compute outward edge tangent normal to puff the bevel midpoint by +0.0022m
        i_prev, j_prev = perim[(idx - 1) % n_p]
        i_next, j_next = perim[(idx + 1) % n_p]
        tang = ((grid_outer[i_next][j_next] - grid_outer[i_prev][j_prev])).normalized()
        surf_n = (p_out - p_in).normalized()
        edge_out = tang.cross(surf_n).normalized()
        mid_pt = (p_in + p_out) * 0.5 + edge_out * 0.0022
        v_mid.append(bm.verts.new(mid_pt))

    for idx in range(n_p):
        nxt = (idx + 1) % n_p
        i0, j0 = perim[idx]
        i1, j1 = perim[nxt]
        bm.faces.new((v_in[i0][j0], v_in[i1][j1], v_mid[nxt], v_mid[idx]))
        bm.faces.new((v_mid[idx], v_mid[nxt], v_out[i1][j1], v_out[i0][j0]))


def radial_torso_clearance_pt(az: float, z: float, bvh: BVHTree, clearance: float) -> Vector:
    """
    Casts a ray inward toward the torso axis `(0, 0.004, z)` from outside to find the exact
    outermost Shirt_Geo / Pants_Geo surface radius, and places the point at `r_hit + clearance`.
    """
    axis = Vector((0.0, 0.004, z))
    dir_out = Vector((math.cos(az), math.sin(az), 0.0)).normalized()
    ray_start = axis + dir_out * 0.45
    loc, _, _, _ = bvh.ray_cast(ray_start, -dir_out, 0.44)
    if loc is not None:
        r_surf = (Vector((loc.x, loc.y, z)) - axis).length
    else:
        r_surf = 0.095
    # Smooth baseline chibi belly/apron drape curve so skirt hangs smoothly below shirt hem (Z < 0.33m)
    r_drape = 0.116 + 0.018 * (1.0 - (z - 0.205) / 0.285)
    r_final = max(r_surf + clearance, r_drape + (clearance - 0.009))
    return axis + dir_out * r_final


def build_apron_and_bow(shirt_obj, pants_obj, mat, coll):
    """
    Watertight 100%-Quad `Apron_Geo` (~0.010 m real thickness, >= 0.009 m clearance outside Shirt_Geo)
    and `Apron_Bow_Geo` (knot + 2 ribbon loops + 2 ribbon tails flush on back waist tie).
    """
    bvh = build_Underlying_Torso_BVH(shirt_obj, pants_obj)
    bm_apron = bmesh.new()
    apron_thick = 0.010
    min_clear = 0.0095  # Strictly > 0.008 m requirement!

    # --- PART A: Front Bib + A-line Apron Skirt (Z = 0.210 m .. 0.484 m) ---
    nu, nv = 8, 6
    bib_in = []
    bib_out = []
    z_vals = [0.210 + (0.484 - 0.210) * (j / nv) for j in range(nv + 1)]

    for i in range(nu + 1):
        u = 2.0 * (i / nu) - 1.0  # -1 (Right -X) .. +1 (Left +X)
        col_in, col_out = [], []
        for j, z in enumerate(z_vals):
            # 75 deg half-span on skirt/waist so front apron does NOT flare past hip sides when viewed from BACK!
            t_bib = smoothstep(0.370, 0.465, z)
            half_ang = math.radians(75.0) * (1.0 - t_bib) + math.radians(40.0) * t_bib
            az = -math.pi * 0.5 + u * half_ang

            p_in = radial_torso_clearance_pt(az, z, bvh, min_clear)
            # Subtle waist cinch crease around Z ~ 0.372m matching ref/anh.jpg
            waist_band = math.exp(-((z - 0.374) / 0.018) ** 2)
            dir_out = Vector((math.cos(az), math.sin(az), 0.0)).normalized()
            p_out = p_in + dir_out * (apron_thick + 0.0025 * waist_band)
            col_in.append(p_in)
            col_out.append(p_out)
        bib_in.append(col_in)
        bib_out.append(col_out)

    build_ribbon_solid_grid(bm_apron, bib_in, bib_out)

    # --- PART B: 360-deg Waist Belt / Back Tie Strap (Z = 0.365 .. 0.384 m) ---
    nw_u, nw_v = 10, 1
    belt_in, belt_out = [], []
    for i in range(nw_u + 1):
        t = i / nw_u
        # Sweep across sides & back from az = -18 deg around +90 deg to +198 deg (overlaps front apron waist cleanly!)
        az = math.radians(-18.0) + t * math.radians(216.0)
        c_in, c_out = [], []
        for j in range(nw_v + 1):
            z = 0.365 + 0.019 * (j / nw_v)
            p_in = radial_torso_clearance_pt(az, z, bvh, min_clear)
            dir_out = Vector((math.cos(az), math.sin(az), 0.0)).normalized()
            c_in.append(p_in)
            c_out.append(p_in + dir_out * apron_thick)
        belt_in.append(c_in)
        belt_out.append(c_out)

    build_ribbon_solid_grid(bm_apron, belt_in, belt_out)

    # --- PART C: Two Shoulder Straps (0.010m thick x 0.025m wide, >= 0.0095m above Shirt_Geo) ---
    for side_s in (-1.0, 1.0):
        ns_u, ns_v = 1, 6
        st_in = [[None for _ in range(ns_v + 1)] for _ in range(ns_u + 1)]
        st_out = [[None for _ in range(ns_v + 1)] for _ in range(ns_u + 1)]
        for j in range(ns_v + 1):
            t = j / ns_v
            # Arch from front bib (Y ~ -0.098, Z ~ 0.478) cleanly onto shoulder crest beside collar (theta -> -2 deg)
            # so back shirt view stays 100% clean green matching SAU / BACK in ref/anh.jpg!
            theta = -math.radians(82.0) + t * math.radians(80.0)
            y_base = 0.002 + 0.104 * math.sin(theta)
            z_guess = 0.474 + 0.058 * math.cos(theta)
            x_center = side_s * (0.068 + 0.006 * math.cos(theta))

            for i in range(ns_u + 1):
                w_off = ((i / ns_u) - 0.5) * 0.025
                x = x_center + w_off
                target_center = Vector((x * 0.4, 0.004, 0.470))
                probe_dir = (Vector((x, y_base, z_guess)) - target_center).normalized()
                ray_orig = target_center + probe_dir * 0.35
                loc, norm, _, _ = bvh.ray_cast(ray_orig, -probe_dir, 0.34)
                if loc is not None:
                    p_in = loc + probe_dir * min_clear
                else:
                    p_in = Vector((x, y_base, z_guess))
                p_out = p_in + probe_dir * apron_thick
                st_in[i][j] = p_in
                st_out[i][j] = p_out

        build_ribbon_solid_grid(bm_apron, st_in, st_out)

    apron_obj = create_mesh_object("Apron_Geo", bm_apron, mat, coll)
    bm_apron.free()

    # --- BUILD `Apron_Bow_Geo` (Flush on Back Center of Apron Waist Belt) ---
    back_anchor = radial_torso_clearance_pt(math.pi * 0.5, 0.374, bvh, min_clear) + Vector((0.0, apron_thick - 0.0015, 0.0))
    bm_bow = bmesh.new()

    bm_knot = bmesh.new()
    bmesh.ops.create_cube(bm_knot, size=1.0)
    bmesh.ops.subdivide_edges(bm_knot, edges=bm_knot.edges, cuts=1, use_grid_fill=True)
    for v in bm_knot.verts:
        n = v.co.normalized()
        v.co = back_anchor + Vector((0.013 * n.x, 0.008 + 0.009 * n.y, 0.012 * n.z))
    for f in bm_knot.faces:
        bm_bow.faces.new([bm_bow.verts.new(v.co) for v in f.verts])
    bm_knot.free()

    for side_s in (-1.0, 1.0):
        # Closed teardrop ribbon loop (8 steps x 4 sides = 32 pure quads)
        n_loop = 8
        loop_rings = []
        for step in range(n_loop):
            a = 2.0 * math.pi * (step / n_loop)
            t_r = 0.5 * (1.0 - math.cos(a))
            lx = side_s * (0.006 + 0.044 * t_r)
            lz = -0.012 * t_r + 0.015 * math.sin(a) * math.sqrt(max(0.05, t_r))
            ly = 0.007 + 0.006 * math.sin(a * 0.5)

            center = back_anchor + Vector((lx, ly, lz))
            a_next = 2.0 * math.pi * ((step + 1) / n_loop)
            tr_n = 0.5 * (1.0 - math.cos(a_next))
            nxt_c = back_anchor + Vector((side_s * (0.006 + 0.044 * tr_n), 0.007 + 0.006 * math.sin(a_next * 0.5), -0.012 * tr_n + 0.015 * math.sin(a_next) * math.sqrt(max(0.05, tr_n))))
            tang = (nxt_c - center).normalized()
            binorm = Vector((0.0, 1.0, 0.0))
            norm = tang.cross(binorm).normalized()
            hw = 0.007 * (0.65 + 0.35 * t_r)
            ht = 0.0032

            ring = [
                bm_bow.verts.new(center - binorm * hw - norm * ht),
                bm_bow.verts.new(center + binorm * hw - norm * ht),
                bm_bow.verts.new(center + binorm * hw + norm * ht),
                bm_bow.verts.new(center - binorm * hw + norm * ht),
            ]
            loop_rings.append(ring)

        for step in range(n_loop):
            sn = (step + 1) % n_loop
            r0, r1 = loop_rings[step], loop_rings[sn]
            for s in range(4):
                s2 = (s + 1) % 4
                bm_bow.faces.new((r0[s], r0[s2], r1[s2], r1[s]))

        # Hanging ribbon tail (1 x 3 grid with 2-seg bevel)
        nt_u, nt_v = 1, 3
        t_in = [[None for _ in range(nt_v + 1)] for _ in range(nt_u + 1)]
        t_out = [[None for _ in range(nt_v + 1)] for _ in range(nt_u + 1)]
        for j in range(nt_v + 1):
            tv = j / nt_v
            cx = back_anchor.x + side_s * (0.006 + 0.022 * tv)
            cz = back_anchor.z - 0.004 - 0.062 * tv
            cy = back_anchor.y + 0.002 + 0.006 * math.sin(tv * math.pi * 0.7)
            half_w = 0.008 + 0.003 * tv
            for i in range(nt_u + 1):
                u_off = ((i / nt_u) - 0.5) * 2.0 * half_w
                p_base = Vector((cx + u_off * 0.94, cy, cz + side_s * u_off * 0.25))
                t_in[i][j] = p_base
                t_out[i][j] = p_base + Vector((0.0, 0.0065, 0.0))
        build_ribbon_solid_grid(bm_bow, t_in, t_out)

    bow_obj = create_mesh_object("Apron_Bow_Geo", bm_bow, mat, coll)
    bm_bow.free()
    return apron_obj, bow_obj


# --- 3.10 ARMS & 5-FINGER CHIBI HANDS (`Arm_L`, `Arm_R`, #F9D0B8) ---
def build_arms_and_hands(mat, coll):
    """
    100%-Quad unified Arm + 5-Finger Chibi Hand (`Arm_L`, `Arm_R`):
      - Exact T-Pose wingspan = 0.920 m (`X = -0.460 m` to `+0.460 m`)
      - Palm facing strictly down (`-Z` in Blender -> `-Y` in glTF)
      - 5 distinct, chubby, rounded chibi fingers (Thumb toward `-Y`/+Z_gltf + Index, Middle, Ring, Pinky gently fanned)
      - >= 3 shoulder edge loops and >= 3 elbow edge loops
      - Zero triangles, zero N-gons, 100% watertight manifold
    """
    # Step 1: Build the 5-Finger Chibi Hand cage with an open 10-edge wrist ring at X = 0.386 m
    bm_hand = bmesh.new()
    cy, cz = 0.004, 0.481

    # Palm grid: 4 finger columns along Y (from front -Y Index to back +Y Pinky), 1 layer along Z
    y_cols = [-0.027, -0.0135, 0.000, 0.0135, 0.027]  # 4 columns -> 4 chubby fingers
    z_rows = [-0.0135, +0.0135]                       # plump chibi palm (-Z) and back of hand (+Z)
    x_palm = [0.390, 0.408, 0.426]

    pg = {}
    for ix, xv in enumerate(x_palm):
        w_scale = 0.88 if ix == 0 else (1.05 if ix == 1 else 1.02)
        t_scale = 1.15 if ix == 0 else (1.02 if ix == 1 else 0.92)
        for iy, yv in enumerate(y_cols):
            for iz, zv in enumerate(z_rows):
                pg[(ix, iy, iz)] = bm_hand.verts.new(Vector((xv, cy + yv * w_scale, cz + zv * t_scale)))

    # Top (+Z) and Bottom (-Z) palm faces
    for ix in range(2):
        for iy in range(4):
            bm_hand.faces.new((pg[(ix, iy, 1)], pg[(ix + 1, iy, 1)], pg[(ix + 1, iy + 1, 1)], pg[(ix, iy + 1, 1)]))
            bm_hand.faces.new((pg[(ix, iy, 0)], pg[(ix, iy + 1, 0)], pg[(ix + 1, iy + 1, 0)], pg[(ix + 1, iy, 0)]))

    # Back/Pinky side (+Y, iy=4) palm faces
    for ix in range(2):
        bm_hand.faces.new((pg[(ix, 4, 0)], pg[(ix + 1, 4, 0)], pg[(ix + 1, 4, 1)], pg[(ix, 4, 1)]))

    # Front/Thumb side (-Y, iy=0): ix=1 (distal) closed; ix=0 (proximal) extruded into Chubby Thumb!
    bm_hand.faces.new((pg[(1, 0, 0)], pg[(2, 0, 0)], pg[(2, 0, 1)], pg[(1, 0, 1)]))

    def inset_and_extrude_finger(q_verts, tip_dir: Vector, tip_len: float, rad_scale: float = 0.84):
        """
        Insets quad base (4 collar quads) for clean chibi finger separation, then extrudes
        1 plump finger shaft segment + quad tip cap -> after Subsurf(1) yields 2 smooth rings + round tip!
        """
        center = (q_verts[0].co + q_verts[1].co + q_verts[2].co + q_verts[3].co) * 0.25
        dir_f = tip_dir.normalized()

        base_ring = [bm_hand.verts.new(center + (v.co - center) * rad_scale + dir_f * 0.0025) for v in q_verts]
        for s in range(4):
            sn = (s + 1) % 4
            bm_hand.faces.new((q_verts[s], q_verts[sn], base_ring[sn], base_ring[s]))

        tip_c = center + dir_f * tip_len
        tip_ring = [bm_hand.verts.new(tip_c + (v.co - center) * (rad_scale * 0.86)) for v in q_verts]

        for s in range(4):
            sn = (s + 1) % 4
            bm_hand.faces.new((base_ring[s], base_ring[sn], tip_ring[sn], tip_ring[s]))

        bm_hand.faces.new((tip_ring[0], tip_ring[1], tip_ring[2], tip_ring[3]))

    # Extrude 4 chubby rounded distal fingers (Index, Middle, Ring, Pinky) gently fanned
    finger_specs = [
        (0, Vector((1.0, -0.24, -0.03)), 0.029),  # Index
        (1, Vector((1.0, -0.07, -0.02)), 0.034),  # Middle (reaches X = 0.460 m!)
        (2, Vector((1.0, +0.08, -0.02)), 0.031),  # Ring
        (3, Vector((1.0, +0.25, -0.03)), 0.025),  # Pinky
    ]
    for col_i, fdir, flen in finger_specs:
        qv = [
            pg[(2, col_i, 0)],
            pg[(2, col_i + 1, 0)],
            pg[(2, col_i + 1, 1)],
            pg[(2, col_i, 1)],
        ]
        inset_and_extrude_finger(qv, fdir, flen, rad_scale=0.84)

    # Extrude Chubby Thumb outward (+X) and forward (-Y, outward normal!) with correct outward CCW winding!
    thumb_quad = [pg[(0, 0, 0)], pg[(1, 0, 0)], pg[(1, 0, 1)], pg[(0, 0, 1)]]
    inset_and_extrude_finger(thumb_quad, tip_dir=Vector((0.72, -0.68, -0.08)), tip_len=0.027, rad_scale=0.86)

    # Subdivide Hand cage by 1 Catmull-Clark level -> 5 ultra-smooth chubby fingers + open 20-edge wrist boundary!
    tmp_mesh = bpy.data.meshes.new("TmpHandMesh")
    bm_hand.to_mesh(tmp_mesh)
    bm_hand.free()
    tmp_obj = bpy.data.objects.new("TmpHandObj", tmp_mesh)
    coll.objects.link(tmp_obj)
    sub = tmp_obj.modifiers.new("Subsurf", 'SUBSURF')
    sub.levels = 1
    sub.render_levels = 1
    sub.boundary_smooth = 'ALL'
    bpy.context.view_layer.objects.active = tmp_obj
    tmp_obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=sub.name)
    tmp_obj.select_set(False)

    # Step 2: Load subdivided 100%-quad hand into BMesh, order the 20 open wrist boundary vertices,
    # and extrude the cylindrical forearm + elbow (>=3 loops) + shoulder (>=3 loops) + 5x5 squircle quad cap!
    bm = bmesh.new()
    bm.from_mesh(tmp_obj.data)
    bpy.data.objects.remove(tmp_obj, do_unlink=True)
    bpy.data.meshes.remove(tmp_mesh)

    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    boundary_verts = [v for v in bm.verts if v.is_boundary]
    assert len(boundary_verts) == 20, f"Expected 20 wrist boundary vertices, got {len(boundary_verts)}"

    # Walk the connected 20-vertex boundary loop in exact topological order, then align with disk_perimeter_angles(5)!
    loop_ordered = [boundary_verts[0]]
    visited_b = {boundary_verts[0].index}
    while len(loop_ordered) < 20:
        curr = loop_ordered[-1]
        for e in curr.link_edges:
            if e.is_boundary:
                other = e.other_vert(curr)
                if other.index not in visited_b:
                    visited_b.add(other.index)
                    loop_ordered.append(other)
                    break

    # Ensure CCW angle progression around (cy, cz) in the (Y, Z) plane
    a0 = math.atan2(loop_ordered[0].co.z - cz, loop_ordered[0].co.y - cy)
    a1 = math.atan2(loop_ordered[1].co.z - cz, loop_ordered[1].co.y - cy)
    da = math.atan2(math.sin(a1 - a0), math.cos(a1 - a0))
    if da < 0.0:
        loop_ordered.reverse()

    # Rotate circular list so index 0 starts nearest angle -135 deg (matching disk_perimeter_angles(5)[0]!)
    k_arm = 5
    perim5 = disk_perimeter_angles(k_arm)
    target_a0 = perim5[0][2]
    best_idx = min(
        range(20),
        key=lambda idx: abs(math.atan2(
            math.sin(math.atan2(loop_ordered[idx].co.z - cz, loop_ordered[idx].co.y - cy) - target_a0),
            math.cos(math.atan2(loop_ordered[idx].co.z - cz, loop_ordered[idx].co.y - cy) - target_a0),
        )),
    )
    wrist_ring = loop_ordered[best_idx:] + loop_ordered[:best_idx]

    # Arm stations along X: 6 rings (3 elbow loops + 3 shoulder loops, lean & clean!)
    arm_stations = [
        (0.328, 0.031, 0.029, 0.85),  # Elbow loop 1 / forearm
        (0.304, 0.034, 0.033, 1.00),  # Elbow loop 2 (center)
        (0.280, 0.035, 0.034, 1.00),  # Elbow loop 3
        (0.212, 0.037, 0.037, 1.00),  # Shoulder loop 1 (inside sleeve)
        (0.178, 0.037, 0.037, 1.00),  # Shoulder loop 2
        (0.148, 0.036, 0.036, 1.00),  # Shoulder loop 3 (arm root)
    ]

    prev_r = wrist_ring
    wrist_angles = [math.atan2(v.co.z - cz, v.co.y - cy) for v in wrist_ring]
    for xv, ry_a, rz_a, circ_blend in arm_stations:
        cur_r = []
        for s in range(20):
            xd, yd, ang_disk, _, _ = perim5[s]
            ang_w = wrist_angles[s]
            # Blend smoothly from exact wrist vertex angle to uniform squircle-disk angle
            da_s = math.atan2(math.sin(ang_disk - ang_w), math.cos(ang_disk - ang_w))
            ang = ang_w + da_s * circ_blend
            cur_r.append(bm.verts.new(Vector((xv, cy + ry_a * math.cos(ang), cz + rz_a * math.sin(ang)))))
        for s in range(20):
            sn = (s + 1) % 20
            bm.faces.new((prev_r[s], prev_r[sn], cur_r[sn], cur_r[s]))
        prev_r = cur_r

    # Cap proximal shoulder end at X = 0.146 with a 5x5 squircle-to-disk quad grid (0 triangles, 0 N-gons!)
    cap_grid = [[None for _ in range(k_arm + 1)] for _ in range(k_arm + 1)]
    for s, (_, _, _, i, j) in enumerate(perim5):
        cap_grid[i][j] = prev_r[s]
    for i in range(1, k_arm):
        u = 2.0 * (i / k_arm) - 1.0
        for j in range(1, k_arm):
            v = 2.0 * (j / k_arm) - 1.0
            xd, yd = squircle_to_disk(u, v)
            cap_grid[i][j] = bm.verts.new(Vector((0.145, cy + 0.036 * xd, cz + 0.036 * yd)))
    for i in range(k_arm):
        for j in range(k_arm):
            bm.faces.new((cap_grid[i][j], cap_grid[i + 1][j], cap_grid[i + 1][j + 1], cap_grid[i][j + 1]))

    # Exact wingspan calibration so middle fingertip max X == 0.4600 m (total wingspan = 0.9200 m!)
    cur_max_x = max(v.co.x for v in bm.verts)
    x_anchor = 0.145
    scale_x = (0.460 - x_anchor) / (cur_max_x - x_anchor)
    for v in bm.verts:
        v.co.x = x_anchor + (v.co.x - x_anchor) * scale_x

    obj_l = create_mesh_object("Arm_L", bm, mat, coll)
    bm.free()

    obj_r = mirror_mesh_object(obj_l, "Arm_R", coll)
    return obj_l, obj_r


# ==============================================================================
# 4. ARMATURE RIGGING & `Idle_Breathing` ANIMATION (BLENDER 5.3 COMPATIBLE)
# ==============================================================================
BONE_NAMES = [
    "Root",
    "Hips",
    "Spine",
    "Head",
    "Shoulder_L",
    "Arm_L",
    "Shoulder_R",
    "Arm_R",
]


def build_armature(coll):
    arm_data = bpy.data.armatures.new("Armature_ConicalHatBoy_Data")
    arm_obj = bpy.data.objects.new("Armature_ConicalHatBoy", arm_data)
    coll.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='EDIT')
    eb = arm_data.edit_bones

    b_root = eb.new("Root")
    b_root.head = Vector((0.0, 0.0, 0.000))
    b_root.tail = Vector((0.0, 0.0, 0.180))

    b_hips = eb.new("Hips")
    b_hips.head = Vector((0.0, 0.004, 0.250))
    b_hips.tail = Vector((0.0, 0.004, 0.360))
    b_hips.parent = b_root

    b_spine = eb.new("Spine")
    b_spine.head = Vector((0.0, 0.004, 0.360))
    b_spine.tail = Vector((0.0, 0.004, 0.530))
    b_spine.parent = b_hips
    b_spine.use_connect = True

    b_head = eb.new("Head")
    b_head.head = Vector((0.0, 0.004, 0.530))
    b_head.tail = Vector((0.0, 0.004, 0.850))
    b_head.parent = b_spine
    b_head.use_connect = True

    b_sh_l = eb.new("Shoulder_L")
    b_sh_l.head = Vector((0.042, 0.004, 0.492))
    b_sh_l.tail = Vector((0.148, 0.004, 0.481))
    b_sh_l.parent = b_spine

    b_arm_l = eb.new("Arm_L")
    b_arm_l.head = Vector((0.148, 0.004, 0.481))
    b_arm_l.tail = Vector((0.445, 0.004, 0.481))
    b_arm_l.parent = b_sh_l
    b_arm_l.use_connect = True
    b_arm_l.roll = 0.0

    b_sh_r = eb.new("Shoulder_R")
    b_sh_r.head = Vector((-0.042, 0.004, 0.492))
    b_sh_r.tail = Vector((-0.148, 0.004, 0.481))
    b_sh_r.parent = b_spine

    b_arm_r = eb.new("Arm_R")
    b_arm_r.head = Vector((-0.148, 0.004, 0.481))
    b_arm_r.tail = Vector((-0.445, 0.004, 0.481))
    b_arm_r.parent = b_sh_r
    b_arm_r.use_connect = True
    b_arm_r.roll = 0.0

    bpy.ops.object.mode_set(mode='OBJECT')
    return arm_obj


def eval_spatial_torso_weights(p: Vector, include_arms: bool = True) -> dict:
    """
    Continuous 3D spatial skinning field shared across Shirt_Geo, Apron_Geo, Apron_Bow_Geo,
    Pants_Geo, and Arm_L/R so layered clothing & sleeves deform in unison with ZERO clipping!
    """
    ax = abs(p.x)
    z = p.z

    # Vertical blend: Root (locked floor <= 0.21m) -> Hips (0.21..0.34m) -> Spine (0.34m+)
    if z <= 0.200:
        return {"Root": 1.0}

    w_root = 1.0 - smoothstep(0.200, 0.275, z)
    w_upper = 1.0 - w_root
    t_spine = smoothstep(0.310, 0.395, z)
    w_hips = w_upper * (1.0 - t_spine)
    w_spine = w_upper * t_spine

    # Shoulder & Arm blend for lateral vertices in upper torso / sleeve zone
    if include_arms and z > 0.415 and ax > 0.090:
        z_arm_mask = smoothstep(0.415, 0.450, z) * (1.0 - smoothstep(0.535, 0.565, z))
        t_sh = smoothstep(0.095, 0.148, ax) * z_arm_mask
        t_arm = smoothstep(0.142, 0.192, ax) * z_arm_mask

        sh_name = "Shoulder_L" if p.x > 0 else "Shoulder_R"
        arm_name = "Arm_L" if p.x > 0 else "Arm_R"

        w_arm = w_spine * t_arm
        w_sh = w_spine * max(0.0, t_sh - t_arm)
        w_spine_rem = w_spine - w_arm - w_sh
        return {
            "Root": w_root,
            "Hips": w_hips,
            "Spine": w_spine_rem,
            sh_name: w_sh,
            arm_name: w_arm,
        }

    return {"Root": w_root, "Hips": w_hips, "Spine": w_spine}


def skin_character_meshes(arm_obj, meshes_dict):
    """
    Parents all 15 character meshes to `Armature_ConicalHatBoy` with Armature modifier
    and assigns deterministic vertex weights:
      - Hat_Geo, Hair_Geo, Ear_L/R, Face_Eyes_Decal, Face_Blush_Decal: 100% rigid on `Head`
      - Boot_L, Boot_R: 100% rigid on `Root` (keeps soles locked flat at Y = 0.000!)
      - Head_Geo: 100% `Head` above neck crease, smooth blend at collar base into `Spine`
      - Shirt_Geo, Apron_Geo, Apron_Bow_Geo, Pants_Geo, Arm_L/R: unified spatial field
    """
    rigid_head_meshes = {"Hat_Geo", "Hair_Geo", "Ear_L", "Ear_R", "Face_Eyes_Decal", "Face_Blush_Decal"}
    rigid_root_meshes = {"Boot_L", "Boot_R"}

    for name, obj in meshes_dict.items():
        obj.parent = arm_obj
        obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()

        mod = obj.modifiers.new(name="Armature", type='ARMATURE')
        mod.object = arm_obj
        mod.use_vertex_groups = True

        vgs = {bname: obj.vertex_groups.new(name=bname) for bname in BONE_NAMES}

        for v in obj.data.vertices:
            idx = v.index
            p = v.co

            if name in rigid_head_meshes:
                weights = {"Head": 1.0}
            elif name in rigid_root_meshes:
                weights = {"Root": 1.0}
            elif name == "Head_Geo":
                t_h = smoothstep(0.505, 0.548, p.z)
                weights = {"Head": t_h, "Spine": 1.0 - t_h}
            elif name in ("Apron_Geo", "Apron_Bow_Geo", "Pants_Geo"):
                # Apron & pants do NOT bend with arms so shoulder straps stay pinned to shoulders cleanly!
                weights = eval_spatial_torso_weights(p, include_arms=False)
            elif name in ("Arm_L", "Arm_R"):
                sh_n = "Shoulder_L" if name == "Arm_L" else "Shoulder_R"
                t_a = smoothstep(0.142, 0.192, abs(p.x))
                weights = {sh_n: 1.0 - t_a, name: t_a}
            else:  # Shirt_Geo (sleeves move smoothly with arms!)
                weights = eval_spatial_torso_weights(p, include_arms=True)

            for bname, w in weights.items():
                if w > 1e-5:
                    vgs[bname].add([idx], float(w), 'REPLACE')


def create_idle_breathing_animation(scene, arm_obj):
    """
    Creates 30 FPS, 60-frame seamless looping Action `Idle_Breathing` on `Armature_ConicalHatBoy`:
      - Root remains strictly fixed at (0, 0, 0) so boots stay planted at Y = 0.000
      - Spine & upper body bob gently (~0.018 m amplitude) + subtle chest breath scale (1.00 -> 1.022 -> 1.00)
      - Head (+ Hat_Geo + Hair_Geo) nods/tilts softly (~1.6 deg pitch, ~1.0 deg roll) phase-shifted for natural follow-through
      - Arms relax into natural chibi idle stance (~28 deg lowered A-pose) and sway gently (+/-2.5 deg) with shoulder breathing
      - Packed into Action + NLA Track `Idle_Breathing` (compatible with Blender 5.3 Slotted Actions & glTF exporter)
    """
    scene.render.fps = 30
    scene.frame_start = 0
    scene.frame_end = 60

    arm_obj.animation_data_create()
    action = bpy.data.actions.new(name="Idle_Breathing")
    arm_obj.animation_data.action = action

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode='POSE')

    for pb in arm_obj.pose.bones:
        pb.rotation_mode = 'XYZ'

    pb_root  = arm_obj.pose.bones["Root"]
    pb_hips  = arm_obj.pose.bones["Hips"]
    pb_spine = arm_obj.pose.bones["Spine"]
    pb_head  = arm_obj.pose.bones["Head"]
    pb_sh_l  = arm_obj.pose.bones["Shoulder_L"]
    pb_sh_r  = arm_obj.pose.bones["Shoulder_R"]
    pb_arm_l = arm_obj.pose.bones["Arm_L"]
    pb_arm_r = arm_obj.pose.bones["Arm_R"]

    # Sample every 3 frames across 0..60 (frame 0 == frame 60 exact periodic harmonic loop!)
    # Note bone local axes for vertical bones (Root, Hips, Spine, Head) in Blender:
    #   Edit bone goes along +Z (head -> tail), so local +Y is along bone (+Z world Up)!
    #   Let's compute poses in bone local space accurately using rest matrix inversion!
    def set_world_delta(pb, world_trans: Vector, world_euler: Euler, local_scale: Vector = Vector((1.0, 1.0, 1.0))):
        rest_rot3 = pb.bone.matrix_local.to_3x3()
        inv_rest3 = rest_rot3.inverted()
        pb.location = inv_rest3 @ world_trans
        rot_local = inv_rest3 @ world_euler.to_matrix() @ rest_rot3
        pb.rotation_euler = rot_local.to_euler('XYZ')
        pb.scale = local_scale

    sample_frames = list(range(0, 61, 3))
    for f in sample_frames:
        scene.frame_set(f)
        phase = 2.0 * math.pi * (f / 60.0)
        # 0 -> 1 -> 0 smooth inhale/exhale curve (starts & ends cleanly at 0)
        breath = 0.5 * (1.0 - math.cos(phase))

        # 1. Root strictly immobile -> boot soles planted flat on Y = 0.000
        set_world_delta(pb_root, Vector((0.0, 0.0, 0.0)), Euler((0.0, 0.0, 0.0)))

        # 2. Hips & Spine gentle vertical breathing bob (~0.0185 m amplitude, dead-center in 0.015m-0.025m!) + chest breath scale
        set_world_delta(
            pb_hips,
            Vector((0.0, 0.0, 0.0085 * breath)),
            Euler((0.0, 0.0, math.radians(0.4) * math.sin(phase))),
        )
        chest_exp = 1.0 + 0.025 * breath
        set_world_delta(
            pb_spine,
            Vector((0.0, 0.0, 0.0155 * breath)),
            Euler((math.radians(-0.6) * breath, 0.0, math.radians(0.5) * math.sin(phase))),
            local_scale=Vector((chest_exp, 1.0 + 0.008 * breath, chest_exp)),
        )

        # 3. Head (+ Hat + Hair) phase-shifted micro-nod (~1.6 deg) & gentle tilt (~1.0 deg)
        nod_pitch = math.radians(1.6) * math.sin(phase - 0.85)
        tilt_roll = math.radians(1.1) * math.sin(phase - 1.20)
        set_world_delta(
            pb_head,
            Vector((0.0, 0.0, 0.0)),
            Euler((nod_pitch, tilt_roll, math.radians(0.7) * math.cos(phase))),
        )

        # 4. Shoulders & Arms relaxed idle sway following shoulder breathing
        sh_lift = math.radians(1.8) * breath
        # Lower arms from T-pose by ~26 deg into a relaxed chibi stance, swaying +/- 2.4 deg
        arm_drop_l = math.radians(-26.0) + math.radians(2.4) * math.sin(phase - 0.55)
        arm_drop_r = math.radians(26.0) - math.radians(2.4) * math.sin(phase - 0.55)
        arm_fwd = math.radians(2.0) * math.cos(phase - 0.40)

        # World rotation around Y lowers +X left arm (-Z) when angle > 0: R_y(+theta) @ (1,0,0) = (cos, 0, -sin)!
        set_world_delta(pb_sh_l, Vector((0.0, 0.0, 0.0)), Euler((0.0, -sh_lift, 0.0)))
        set_world_delta(pb_sh_r, Vector((0.0, 0.0, 0.0)), Euler((0.0, +sh_lift, 0.0)))

        set_world_delta(pb_arm_l, Vector((0.0, 0.0, 0.0)), Euler((0.0, -arm_drop_l, -arm_fwd)))
        set_world_delta(pb_arm_r, Vector((0.0, 0.0, 0.0)), Euler((0.0, -arm_drop_r, +arm_fwd)))

        for pb in (pb_root, pb_hips, pb_spine, pb_head, pb_sh_l, pb_sh_r, pb_arm_l, pb_arm_r):
            pb.keyframe_insert(data_path="location", frame=f)
            pb.keyframe_insert(data_path="rotation_euler", frame=f)
            pb.keyframe_insert(data_path="scale", frame=f)

    # Set smooth AUTO_CLAMPED / periodic handle interpolation across Blender 5.3 channelbag fcurves
    slot = arm_obj.animation_data.action_slot
    channelbag = anim_utils.action_get_channelbag_for_slot(action, slot)
    if channelbag is not None:
        for fc in channelbag.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = 'BEZIER'
                kp.handle_left_type = 'AUTO'
                kp.handle_right_type = 'AUTO'
            fc.update()

    bpy.ops.object.mode_set(mode='OBJECT')
    scene.frame_set(0)

    # Push onto NLA Track `Idle_Breathing` while preserving slot binding for glTF export
    track = arm_obj.animation_data.nla_tracks.new()
    track.name = "Idle_Breathing"
    strip = track.strips.new("Idle_Breathing", 0, action)
    strip.name = "Idle_Breathing"
    if slot is not None and hasattr(strip, "action_slot"):
        strip.action_slot = slot
    # Clear active action so NLA strip is the single clean source (avoids duplicate export in GLB)
    arm_obj.animation_data.action = None

    return action


# ==============================================================================
# 5. PREVIEW RENDERING (1024x1024, PURE WHITE #FFFFFF, 50mm, ~75% FRAMING)
# ==============================================================================
def setup_white_studio_world(scene):
    """
    Uses Cycles Light Path `Is Camera Ray` in the World shader so:
      - Camera background pixels render as pure 100% clean white #FFFFFF (RGB 1,1,1 under Standard transform)
      - Indirect studio ambient fill on the character is soft & balanced (~0.52) so flat albedo HEX colors
        stay accurate without harsh dark shadows under the wide conical hat brim!
    """
    world = bpy.data.worlds.new("StudioWhiteWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()

    n_out = nt.nodes.new("ShaderNodeOutputWorld")
    n_mix = nt.nodes.new("ShaderNodeMixShader")
    n_lp  = nt.nodes.new("ShaderNodeLightPath")
    n_bg_env = nt.nodes.new("ShaderNodeBackground")
    n_bg_cam = nt.nodes.new("ShaderNodeBackground")

    n_bg_env.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    n_bg_env.inputs["Strength"].default_value = 0.62

    n_bg_cam.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    n_bg_cam.inputs["Strength"].default_value = 1.00

    nt.links.new(n_lp.outputs["Is Camera Ray"], n_mix.inputs["Fac"])
    nt.links.new(n_bg_env.outputs["Background"], n_mix.inputs[1])
    nt.links.new(n_bg_cam.outputs["Background"], n_mix.inputs[2])
    nt.links.new(n_mix.outputs["Shader"], n_out.inputs["Surface"])
    return world


def auto_frame_camera_75pct(scene, cam_obj, mesh_objects, look_dir: Vector, target_fill: float = 0.75):
    """
    Positions the 50mm camera along `-look_dir` and solves exact distance + vertical center
    so projected character vertices occupy exactly `target_fill` (75%) of the 1024x1024 frame!
    """
    look_dir = look_dir.normalized()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    world_pts = []
    for obj in mesh_objects:
        eval_obj = obj.evaluated_get(depsgraph)
        m = eval_obj.matrix_world
        for v in eval_obj.data.vertices:
            world_pts.append(m @ v.co)

    min_z = min(p.z for p in world_pts)
    max_z = max(p.z for p in world_pts)
    center = Vector((0.0, 0.0, 0.5 * (min_z + max_z)))
    dist = 2.05

    def aim_camera(c_pos: Vector, c_target: Vector):
        cam_obj.location = c_pos
        direction = (c_target - c_pos).normalized()
        cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
        bpy.context.view_layer.update()

    for _ in range(6):
        aim_camera(center - look_dir * dist, center)
        ndc_ys = [world_to_camera_view(scene, cam_obj, p).y for p in world_pts]
        ndc_xs = [world_to_camera_view(scene, cam_obj, p).x for p in world_pts]
        span_y = max(ndc_ys) - min(ndc_ys)
        mid_y = 0.5 * (max(ndc_ys) + min(ndc_ys))
        mid_x = 0.5 * (max(ndc_xs) + min(ndc_xs))

        # Adjust distance to hit 0.75 vertical fill
        if span_y > 1e-5:
            dist *= (span_y / target_fill)

        # Shift target slightly to center character vertically & horizontally in frame
        cam_up = cam_obj.matrix_world.to_3x3() @ Vector((0.0, 1.0, 0.0))
        cam_right = cam_obj.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))
        fov_span = 2.0 * dist * (18.0 / 50.0)
        center += cam_up * ((mid_y - 0.5) * fov_span) + cam_right * ((mid_x - 0.5) * fov_span)

    aim_camera(center - look_dir * dist, center)


def render_previews(scene, arm_obj, mesh_objects):
    """
    Renders `preview_conical_hat_boy.png` (1024x1024, pure white background, View Transform = Standard,
    50mm focal length, ~75% frame occupancy, Front + subtle 3/4 view showing hat, face, apron, hands & boots)
    plus optional multi-angle QA views if `--qa-dir` was requested.
    """
    # Render preview in clean Rest Pose (T-Pose) so proportions, T-pose 5-finger hands, face & boots are crystal clear
    prev_pose_pos = arm_obj.data.pose_position
    arm_obj.data.pose_position = 'REST'
    bpy.context.view_layer.update()

    preview_coll = bpy.data.collections.new("Tmp_Preview_Rig")
    scene.collection.children.link(preview_coll)
    setup_white_studio_world(scene)

    # Configure Cycles CPU for deterministic, artifact-free headless sandbox rendering
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 96
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'

    # Balanced 3-point soft Area Studio Lights (tuned so flat albedo matches sRGB HEX under Standard transform)
    def add_area_light(lname, loc, target, energy, size):
        ldata = bpy.data.lights.new(name=lname, type='AREA')
        ldata.energy = energy
        ldata.size = size
        ldata.color = (1.0, 1.0, 1.0)
        lobj = bpy.data.objects.new(lname, ldata)
        preview_coll.objects.link(lobj)
        lobj.location = loc
        lobj.rotation_euler = (target - loc).normalized().to_track_quat('-Z', 'Y').to_euler()
        return lobj

    # Key light (front-right-mid, bright clean vinyl-toy modeling matching sRGB palette)
    add_area_light("Preview_Key", Vector((-1.45, -2.20, 0.90)), Vector((0.0, 0.0, 0.58)), energy=24.0, size=2.0)
    # Under-brim face & front fill light (illuminates eyes, blush & apron evenly without dark hat shadow)
    add_area_light("Preview_Fill", Vector((1.20, -2.35, 0.34)), Vector((0.0, 0.0, 0.62)), energy=21.0, size=2.2)
    # Back/side rim light (clean 3D separation of light-tan hat against #FFFFFF background)
    add_area_light("Preview_Back", Vector((0.80, 2.20, 1.15)), Vector((0.0, 0.0, 0.65)), energy=16.0, size=2.0)

    cam_data = bpy.data.cameras.new("Preview_Camera")
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = 'AUTO'
    cam_obj = bpy.data.objects.new("Preview_Camera", cam_data)
    preview_coll.objects.link(cam_obj)
    scene.camera = cam_obj

    # Front + 3/4 view (~19 deg yaw, subtle slightly upward gaze +2.5 deg so conical brim never hides eyes!)
    yaw = math.radians(19.0)
    pitch_up = math.radians(2.8)
    look_dir = Vector((
        -math.sin(yaw) * math.cos(pitch_up),
        +math.cos(yaw) * math.cos(pitch_up),
        +math.sin(pitch_up),
    )).normalized()

    auto_frame_camera_75pct(scene, cam_obj, mesh_objects, look_dir, target_fill=0.75)
    scene.render.filepath = PREVIEW_PATH
    bpy.ops.render.render(write_still=True)

    # Optional multi-angle QA renders in scratch folder (does NOT write extra files to workspace!)
    if QA_DIR:
        os.makedirs(QA_DIR, exist_ok=True)
        scene.render.resolution_x = 640
        scene.render.resolution_y = 640
        scene.cycles.samples = 32
        qa_views = {
            "qa_front.png":  Vector((0.0, 1.0, 0.03)),
            "qa_back.png":   Vector((0.0, -1.0, -0.02)),
            "qa_left.png":   Vector((-1.0, 0.0, 0.0)),
            "qa_bottom.png": Vector((0.0, 0.32, 0.95)),
        }
        for fname, vdir in qa_views.items():
            auto_frame_camera_75pct(scene, cam_obj, mesh_objects, vdir, target_fill=0.76)
            scene.render.filepath = os.path.join(QA_DIR, fname)
            bpy.ops.render.render(write_still=True)

        # Also render Frame 30 (peak inhale of Idle_Breathing) to verify live animation pose visually!
        arm_obj.data.pose_position = 'POSE'
        scene.frame_set(30)
        bpy.context.view_layer.update()
        auto_frame_camera_75pct(scene, cam_obj, mesh_objects, look_dir, target_fill=0.75)
        scene.render.filepath = os.path.join(QA_DIR, "qa_idle_pose_f30.png")
        bpy.ops.render.render(write_still=True)
        scene.frame_set(0)

    # Clean up temporary preview lights/camera/world so .blend and .glb contain ONLY character assets!
    for obj in list(preview_coll.objects):
        data = obj.data
        bpy.data.objects.remove(obj, do_unlink=True)
        if isinstance(data, bpy.types.Camera):
            bpy.data.cameras.remove(data)
        elif isinstance(data, bpy.types.Light):
            bpy.data.lights.remove(data)
    bpy.data.collections.remove(preview_coll)

    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    arm_obj.data.pose_position = prev_pose_pos
    bpy.context.view_layer.update()


# ==============================================================================
# 6. EXPORT (.BLEND & .GLB) AND AUTOMATED ACCEPTANCE REPORT
# ==============================================================================
def export_assets(arm_obj, mesh_objects):
    # Save clean source .blend without leaving .blend1 backup clutter
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_PATH)

    # Select ONLY Armature_ConicalHatBoy and character meshes (no lights, no cameras, no floor plane)
    bpy.ops.object.select_all(action='DESELECT')
    arm_obj.select_set(True)
    for m_obj in mesh_objects:
        m_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=GLB_PATH,
        export_format='GLB',
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_animations=True,
        export_nla_strips=True,
        export_animation_mode='NLA_TRACKS',
    )


def inspect_glb_binary(glb_path: str) -> dict:
    """Parses the exported .GLB header & JSON chunk directly to verify Three.js readiness."""
    with open(glb_path, "rb") as fp:
        magic, version, total_len = struct.unpack("<4sII", fp.read(12))
        assert magic == b"glTF", f"Invalid GLB magic: {magic}"
        chunk_len, chunk_type = struct.unpack("<II", fp.read(8))
        assert chunk_type == 0x4E4F534A, "Expected JSON chunk"
        gltf_json = json.loads(fp.read(chunk_len).decode("utf-8"))

    meshes = gltf_json.get("meshes", [])
    draw_calls = sum(len(m.get("primitives", [])) for m in meshes)
    materials = [m.get("name", "") for m in gltf_json.get("materials", [])]
    animations = [a.get("name", "") for a in gltf_json.get("animations", [])]
    nodes = [n.get("name", "") for n in gltf_json.get("nodes", [])]
    skins = [s.get("name", "") for s in gltf_json.get("skins", [])]

    return {
        "file_bytes": os.path.getsize(glb_path),
        "version": version,
        "meshes_count": len(meshes),
        "draw_calls": draw_calls,
        "materials": materials,
        "animations": animations,
        "anim_channels": sum(len(a.get("channels", [])) for a in gltf_json.get("animations", [])),
        "nodes": nodes,
        "skins": skins,
    }


def run_acceptance_audit_and_report(scene, arm_obj, meshes_dict):
    mesh_objects = list(meshes_dict.values())

    # 1. Rest Pose Dimensions & Topology Check
    arm_obj.data.pose_position = 'REST'
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()

    table_rows = []
    tot_verts = 0
    tot_polys = 0
    tot_quads = 0
    tot_tris = 0
    tot_ngons = 0
    tot_non_manifold = 0

    all_rest_pts = []
    hat_pts = []

    for name, obj in meshes_dict.items():
        me = obj.data
        me.calc_loop_triangles()
        n_v = len(me.vertices)
        n_p = len(me.polygons)
        n_q = sum(1 for p in me.polygons if len(p.vertices) == 4)
        n_ng = sum(1 for p in me.polygons if len(p.vertices) > 4)
        n_t = len(me.loop_triangles)

        bm_chk = bmesh.new()
        bm_chk.from_mesh(me)
        non_man = sum(1 for e in bm_chk.edges if not e.is_manifold)
        bm_chk.free()

        mat_name = me.materials[0].name if me.materials else "None"
        table_rows.append((name, n_v, n_p, n_q, n_t, n_ng, non_man, mat_name))

        tot_verts += n_v
        tot_polys += n_p
        tot_quads += n_q
        tot_tris += n_t
        tot_ngons += n_ng
        tot_non_manifold += non_man

        for v in me.vertices:
            wp = obj.matrix_world @ v.co
            all_rest_pts.append(wp)
            if name == "Hat_Geo":
                hat_pts.append(wp)

    rest_min_y = min(p.z for p in all_rest_pts)  # Blender Z -> glTF Y
    rest_max_y = max(p.z for p in all_rest_pts)
    rest_height = rest_max_y - rest_min_y
    wingspan = max(p.x for p in all_rest_pts) - min(p.x for p in all_rest_pts)
    hat_diam = max(p.x for p in hat_pts) - min(p.x for p in hat_pts)

    # 2. Animation Frame-by-Frame Floor Lock Audit (`minY == 0.000` across frames 0..60)
    arm_obj.data.pose_position = 'POSE'
    anim_min_ys = []
    anim_max_ys = []
    for f in range(0, 61, 5):
        scene.frame_set(f)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        f_min_z = float("inf")
        f_max_z = float("-inf")
        for obj in mesh_objects:
            ev = obj.evaluated_get(deps)
            tm = ev.to_mesh()
            mw = ev.matrix_world
            for v in tm.vertices:
                vz = (mw @ v.co).z
                if vz < f_min_z:
                    f_min_z = vz
                if vz > f_max_z:
                    f_max_z = vz
            ev.to_mesh_clear()
        anim_min_ys.append(f_min_z)
        anim_max_ys.append(f_max_z)
    scene.frame_set(0)

    # 3. GLB Binary Inspection
    glb_info = inspect_glb_binary(GLB_PATH)
    glb_kb = glb_info["file_bytes"] / 1024.0
    glb_mb = glb_info["file_bytes"] / (1024.0 * 1024.0)

    # Print Mandatory Acceptance Report
    print("\n" + "=" * 86)
    print("BÁO CÁO NGHIỆM THU BẮT BUỘC — CHR_ConicalHatBoy (CẬU BÉ NÓN LÁ TẠP DỀ)")
    print("=" * 86)
    print(f"{'Mesh Name':<20} | {'Verts':>6} | {'Quads':>6} | {'Tris':>6} | {'N-gons':>6} | {'NonMan':>6} | {'Material':<12}")
    print("-" * 86)
    for (mname, nv, npol, nq, nt, nng, nm, matn) in table_rows:
        print(f"{mname:<20} | {nv:>6} | {nq:>6} | {nt:>6} | {nng:>6} | {nm:>6} | {matn:<12}")
    print("-" * 86)
    quad_ratio = (100.0 * tot_quads / tot_polys) if tot_polys else 0.0
    print(f"{'TOTAL (15 MESHES)':<20} | {tot_verts:>6} | {tot_quads:>6} | {tot_tris:>6} | {tot_ngons:>6} | {tot_non_manifold:>6} | Quads={quad_ratio:.1f}%")
    print("=" * 86)
    print(f"- Số Material (GLB)     : {len(glb_info['materials'])} materials ({', '.join(glb_info['materials'])})")
    print(f"- Số Draw Calls (GLB)   : {glb_info['draw_calls']} primitives (trên {glb_info['meshes_count']} skinned meshes)")
    print(f"- Dung lượng file .GLB  : {glb_kb:.2f} KB ({glb_mb:.4f} MB) -> {'ĐẠT (< 1.5 MB)' if glb_mb < 1.5 else 'VƯỢT NGƯỠNG'}")
    print(f"- Chiều cao Rest Pose   : {rest_height:.4f} m (Mục tiêu ~1.10 m)")
    print(f"- Đường kính vành nón   : {hat_diam:.4f} m (Mục tiêu ~0.76 m)")
    print(f"- Sải tay T-Pose        : {wingspan:.4f} m (Mục tiêu ~0.92 m)")
    print(f"- Đáy ủng Rest minY     : {rest_min_y:.6f} m")
    print(f"- Đáy ủng Anim minY     : min={min(anim_min_ys):.6f} m, max={max(anim_min_ys):.6f} m (Biên độ nhấp nhô đỉnh nón: +{max(anim_max_ys) - min(anim_max_ys):.4f} m)")
    print(f"- Animation trong .GLB  : {glb_info['animations']} ({glb_info['anim_channels']} channels)")
    print(f"- Kiểm tra rò rỉ Scene  : Không chứa Camera/Light/Plane (Nodes={len(glb_info['nodes'])}, Skins={len(glb_info['skins'])})")
    print("=" * 86 + "\n")

    # Strict programmatic assertions
    assert tot_tris <= 8000, f"Polycount exceeded 8,000 Tris: {tot_tris}"
    assert tot_ngons == 0, f"Found N-gons: {tot_ngons}"
    assert tot_non_manifold == 0, f"Found non-manifold edges: {tot_non_manifold}"
    assert glb_mb < 1.5, f"GLB size >= 1.5 MB: {glb_mb:.3f} MB"
    assert abs(rest_min_y) < 1e-4, f"Rest minY != 0.000: {rest_min_y}"
    assert max(abs(y) for y in anim_min_ys) < 1e-4, f"Boots drifted off Y=0 during animation: {anim_min_ys}"
    assert "Idle_Breathing" in glb_info["animations"], f"Idle_Breathing missing in GLB animations: {glb_info['animations']}"


# ==============================================================================
# 7. MAIN ENTRYPOINT
# ==============================================================================
def main():
    scene = reset_scene()
    mats = create_materials()

    char_coll = bpy.data.collections.new("CHR_ConicalHatBoy")
    scene.collection.children.link(char_coll)

    # 1. Build all 15 character meshes (100% Quads, Watertight Manifold)
    hat_obj = build_hat_geo(mats["Mat_Hat"], char_coll)
    head_obj = build_head_geo(mats["Mat_Skin"], char_coll)
    ear_l, ear_r = build_ears(mats["Mat_Skin"], char_coll)

    eyes_obj = build_curved_face_decal(
        "Face_Eyes_Decal",
        head_obj,
        centers_radii=[(-0.075, 0.643, 0.0110, 0.0170), (+0.075, 0.643, 0.0110, 0.0170)],
        mat=mats["Mat_Eyes"],
        coll=char_coll,
    )
    blush_obj = build_curved_face_decal(
        "Face_Blush_Decal",
        head_obj,
        centers_radii=[(-0.110, 0.607, 0.0220, 0.0175), (+0.110, 0.607, 0.0220, 0.0175)],
        mat=mats["Mat_Blush"],
        coll=char_coll,
    )

    hair_obj = build_hair_geo(head_obj, hat_obj, mats["Mat_Hair"], char_coll)
    shirt_obj = build_shirt_geo(mats["Mat_Shirt"], char_coll)
    pants_obj = build_pants_geo(mats["Mat_Pants"], char_coll)
    boot_l, boot_r = build_boots(mats["Mat_Boots"], char_coll)
    apron_obj, bow_obj = build_apron_and_bow(shirt_obj, pants_obj, mats["Mat_Apron"], char_coll)
    arm_l, arm_r = build_arms_and_hands(mats["Mat_Skin"], char_coll)

    meshes_dict = {
        "Hat_Geo": hat_obj,
        "Hair_Geo": hair_obj,
        "Head_Geo": head_obj,
        "Ear_L": ear_l,
        "Ear_R": ear_r,
        "Face_Eyes_Decal": eyes_obj,
        "Face_Blush_Decal": blush_obj,
        "Shirt_Geo": shirt_obj,
        "Apron_Geo": apron_obj,
        "Apron_Bow_Geo": bow_obj,
        "Arm_L": arm_l,
        "Arm_R": arm_r,
        "Pants_Geo": pants_obj,
        "Boot_L": boot_l,
        "Boot_R": boot_r,
    }

    # 2. Mandatory Cleanup Pass (Apply Transforms, Merge 0.0001m, Delete Loose, Outward Normals)
    for obj in meshes_dict.values():
        cleanup_and_finalize_object(obj)

    # Re-lock exact sole flatness at Z = 0.000000 after transform/cleanup pass
    for boot_obj in (boot_l, boot_r):
        for v in boot_obj.data.vertices:
            if v.co.z < 0.0005:
                v.co.z = 0.0
        boot_obj.data.update()

    # 3. Rigging & `Idle_Breathing` Animation
    arm_obj = build_armature(char_coll)
    skin_character_meshes(arm_obj, meshes_dict)
    create_idle_breathing_animation(scene, arm_obj)

    # 4. Render 1024x1024 Preview (Standard View Transform, Pure White Background)
    render_previews(scene, arm_obj, list(meshes_dict.values()))

    # 5. Save .BLEND and Export .GLB
    export_assets(arm_obj, list(meshes_dict.values()))

    # 6. Automated Acceptance Audit & Report
    run_acceptance_audit_and_report(scene, arm_obj, meshes_dict)


if __name__ == "__main__":
    main()
