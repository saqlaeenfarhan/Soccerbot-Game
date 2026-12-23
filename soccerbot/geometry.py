"""Procedural 3D geometry builders for the competition arena, hall, ball, and custom SoccerBots."""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

from panda3d.core import (
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    NodePath,
    Texture,
    TransparencyAttrib,
    Vec3,
    Vec4,
)

from .bot_config import BotConfig
from .constants import (
    ARENA_HALF_L,
    ARENA_HALF_W,
    ARENA_LENGTH,
    ARENA_WIDTH,
    BALL_RADIUS,
    CM_TO_M,
    GOAL_DEPTH,
    GOAL_HALF_W,
    GOAL_HEIGHT,
    GOAL_WIDTH,
    WALL_HEIGHT,
)


def _create_box_node(
    name: str,
    sx: float,
    sy: float,
    sz: float,
    uv_scale: Tuple[float, float] = (1.0, 1.0),
) -> GeomNode:
    """Create an axis-aligned box centered at (0,0,0) with outward normals and UVs."""
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    vformat = GeomVertexFormat.get_v3n3t2()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UH_static)

    faces = [
        # +Z top (CCW looking from +Z down)
        ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (0, 0, 1)),
        # -Z bottom (CCW looking from -Z up)
        ((-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz), (0, 0, -1)),
        # +X front (CCW looking from +X toward origin)
        ((hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz), (1, 0, 0)),
        # -X back (CCW looking from -X toward origin)
        ((-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-1, 0, 0)),
        # +Y left (CCW looking from +Y toward origin)
        ((hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (0, 1, 0)),
        # -Y right (CCW looking from -Y toward origin)
        ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz), (0, -1, 0)),
    ]
    us, vs = uv_scale
    uvs = ((0, 0), (us, 0), (us, vs), (0, vs))
    idx = 0
    for p0, p1, p2, p3, nrm in faces:
        # Verify outward CCW winding via cross product (p1-p0)x(p2-p0) . nrm > 0
        e1 = Vec3(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2])
        e2 = Vec3(p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2])
        if e1.cross(e2).dot(Vec3(*nrm)) < 0:
            quad = (p0, p3, p2, p1)
        else:
            quad = (p0, p1, p2, p3)
        for pt, uv in zip(quad, uvs):
            vw.addData3f(*pt)
            nw.addData3f(*nrm)
            tw.addData2f(*uv)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    return node


def make_box(
    parent: NodePath,
    name: str,
    size: Tuple[float, float, float],
    pos: Tuple[float, float, float] = (0, 0, 0),
    hpr: Tuple[float, float, float] = (0, 0, 0),
    color: Tuple[float, float, float, float] = (1, 1, 1, 1),
    tex: Texture | None = None,
    uv_scale: Tuple[float, float] = (1.0, 1.0),
) -> NodePath:
    np = parent.attachNewNode(_create_box_node(name, *size, uv_scale=uv_scale))
    np.setPos(*pos)
    np.setHpr(*hpr)
    np.setColor(*color)
    if tex is not None:
        np.setTexture(tex, 1)
    return np


def make_cylinder(
    parent: NodePath,
    name: str,
    radius: float,
    length: float,
    axis: str = "y",
    segments: int = 20,
    pos: Tuple[float, float, float] = (0, 0, 0),
    color: Tuple[float, float, float, float] = (0.12, 0.12, 0.14, 1.0),
) -> NodePath:
    """Create a solid cylinder aligned along X, Y, or Z."""
    vformat = GeomVertexFormat.get_v3n3t2()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UH_static)

    hl = length * 0.5

    def to_axis(a: float, b: float, c: float) -> Tuple[float, float, float]:
        if axis == "z":
            return (a, b, c)
        if axis == "x":
            return (c, a, b)
        return (a, c, b)  # default y-axis (wheel axle)

    idx = 0
    for i in range(segments):
        th0 = 2.0 * math.pi * i / segments
        th1 = 2.0 * math.pi * (i + 1) / segments
        c0, s0 = math.cos(th0), math.sin(th0)
        c1, s1 = math.cos(th1), math.sin(th1)

        # Side quad (ensure outward CCW winding for all axes)
        pts = [
            to_axis(radius * c0, radius * s0, -hl),
            to_axis(radius * c1, radius * s1, -hl),
            to_axis(radius * c1, radius * s1, hl),
            to_axis(radius * c0, radius * s0, hl),
        ]
        n0 = to_axis(c0, s0, 0)
        n1 = to_axis(c1, s1, 0)
        nrms = [n0, n1, n1, n0]
        e1 = Vec3(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1], pts[1][2] - pts[0][2])
        e2 = Vec3(pts[2][0] - pts[0][0], pts[2][1] - pts[0][1], pts[2][2] - pts[0][2])
        u0, u1 = i / segments, (i + 1) / segments
        uvs_q = [(u0, 0), (u1, 0), (u1, 1), (u0, 1)]
        if e1.cross(e2).dot(Vec3(*n0)) < 0:
            pts = [pts[0], pts[3], pts[2], pts[1]]
            nrms = [nrms[0], nrms[3], nrms[2], nrms[1]]
            uvs_q = [uvs_q[0], uvs_q[3], uvs_q[2], uvs_q[1]]
        for pt, nr, uv in zip(pts, nrms, uvs_q):
            vw.addData3f(*pt)
            nw.addData3f(*nr)
            tw.addData2f(*uv)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4

        # End caps (ensure outward CCW winding)
        for sign in (-1.0, 1.0):
            cn = to_axis(0, 0, sign)
            p_c = to_axis(0, 0, sign * hl)
            p_a = to_axis(radius * c0, radius * s0, sign * hl)
            p_b = to_axis(radius * c1, radius * s1, sign * hl)
            ea = Vec3(p_a[0] - p_c[0], p_a[1] - p_c[1], p_a[2] - p_c[2])
            eb = Vec3(p_b[0] - p_c[0], p_b[1] - p_c[1], p_b[2] - p_c[2])
            order = (p_c, p_a, p_b) if ea.cross(eb).dot(Vec3(*cn)) >= 0 else (p_c, p_b, p_a)
            for pt in order:
                vw.addData3f(*pt)
                nw.addData3f(*cn)
                tw.addData2f(0.5, 0.5)
            tris.addVertices(idx, idx + 1, idx + 2)
            idx += 3

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np = parent.attachNewNode(node)
    np.setPos(*pos)
    np.setColor(*color)
    return np


def make_sphere(
    parent: NodePath,
    name: str,
    radius: float,
    rings: int = 16,
    sectors: int = 24,
    color: Tuple[float, float, float, float] = (1, 1, 1, 1),
    tex: Texture | None = None,
) -> NodePath:
    vformat = GeomVertexFormat.get_v3n3t2()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UH_static)

    for r in range(rings + 1):
        phi = math.pi * r / rings
        sp, cp = math.sin(phi), math.cos(phi)
        for s in range(sectors + 1):
            theta = 2.0 * math.pi * s / sectors
            nx, ny, nz = sp * math.cos(theta), sp * math.sin(theta), cp
            vw.addData3f(radius * nx, radius * ny, radius * nz)
            nw.addData3f(nx, ny, nz)
            tw.addData2f(s / sectors, r / rings)

    stride = sectors + 1
    for r in range(rings):
        for s in range(sectors):
            i0 = r * stride + s
            i1 = i0 + 1
            i2 = i0 + stride
            i3 = i2 + 1
            tris.addVertices(i0, i2, i1)
            tris.addVertices(i1, i2, i3)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np = parent.attachNewNode(node)
    np.setColor(*color)
    if tex is not None:
        np.setTexture(tex, 1)
    return np


def make_wedge_mesh(
    parent: NodePath,
    name: str,
    length: float,
    width: float,
    height: float,
    pos: Tuple[float, float, float] = (0, 0, 0),
    color: Tuple[float, float, float, float] = (0.2, 0.4, 0.85, 1.0),
) -> NodePath:
    """Right-triangular sloped ramp pointing toward +X (tall at -X/2, razor-low at +X/2)."""
    hx, hy, hz = length * 0.5, width * 0.5, height * 0.5
    vformat = GeomVertexFormat.get_v3n3t2()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UH_static)

    # Vertices of wedge: back-bottom (-hx,±hy,-hz), front-tip (+hx,±hy,-hz), back-top (-hx,±hy,+hz)
    blb = (-hx, -hy, -hz)
    brb = (-hx, hy, -hz)
    flb = (hx, -hy, -hz)
    frb = (hx, hy, -hz)
    blt = (-hx, -hy, hz)
    brt = (-hx, hy, hz)

    idx = 0

    def add_quad(a, b, c, d, n):
        nonlocal idx
        e1 = Vec3(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        e2 = Vec3(c[0] - a[0], c[1] - a[1], c[2] - a[2])
        quad = (a, b, c, d) if e1.cross(e2).dot(Vec3(*n)) >= 0 else (a, d, c, b)
        for pt, uv in zip(quad, ((0, 0), (1, 0), (1, 1), (0, 1))):
            vw.addData3f(*pt)
            nw.addData3f(*n)
            tw.addData2f(*uv)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4

    def add_tri(a, b, c, n):
        nonlocal idx
        e1 = Vec3(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        e2 = Vec3(c[0] - a[0], c[1] - a[1], c[2] - a[2])
        tri = (a, b, c) if e1.cross(e2).dot(Vec3(*n)) >= 0 else (a, c, b)
        for pt, uv in zip(tri, ((0, 0), (1, 0), (0, 1))):
            vw.addData3f(*pt)
            nw.addData3f(*n)
            tw.addData2f(*uv)
        tris.addVertices(idx, idx + 1, idx + 2)
        idx += 3

    # Sloped top face
    slope_n = Vec3(height, 0, length)
    slope_n.normalize()
    add_quad(blt, flb, frb, brt, (slope_n.x, slope_n.y, slope_n.z))
    # Bottom face
    add_quad(brb, frb, flb, blb, (0, 0, -1))
    # Back face
    add_quad(brb, blb, blt, brt, (-1, 0, 0))
    # Side triangles
    add_tri(blb, flb, blt, (0, -1, 0))
    add_tri(brb, brt, frb, (0, 1, 0))

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np = parent.attachNewNode(node)
    np.setPos(*pos)
    np.setColor(*color)
    return np


def build_arena_visuals(parent: NodePath, textures: Dict[str, Texture]) -> NodePath:
    """Build the 10x6 ft Robo Soccer arena inside a competition hall."""
    root = parent.attachNewNode("arena_visuals")

    # 1. Competition Hall floor & backdrop walls
    make_box(
        root,
        "hall_floor",
        (16.0, 12.0, 0.1),
        pos=(0, 0, -0.14),
        color=(0.75, 0.78, 0.82, 1.0),
        tex=textures.get("hall_floor"),
        uv_scale=(10.0, 8.0),
    )
    # Hall perimeter walls (distant university auditorium enclosure)
    wall_col = (0.18, 0.21, 0.27, 1.0)
    make_box(root, "hall_wall_n", (16.0, 0.2, 5.2), pos=(0, 6.0, 2.4), color=wall_col)
    make_box(root, "hall_wall_s", (16.0, 0.2, 5.2), pos=(0, -6.0, 2.4), color=wall_col)
    make_box(root, "hall_wall_w", (0.2, 12.0, 5.2), pos=(-8.0, 0, 2.4), color=wall_col)
    make_box(root, "hall_wall_e", (0.2, 12.0, 5.2), pos=(8.0, 0, 2.4), color=wall_col)

    # Overhead lighting truss beam (raised high at z=7.8m so vertical Top-Down camera has clear view)
    make_box(root, "truss_beam", (5.6, 0.14, 0.14), pos=(0, 0, 7.85), color=(0.24, 0.26, 0.30, 1.0))
    for lx in (-1.6, 0.0, 1.6):
        lamp = make_box(root, f"lamp_{lx}", (0.36, 0.22, 0.06), pos=(lx, 0, 7.75), color=(0.98, 0.99, 1.0, 1.0))
        lamp.setLightOff(1)

    # Restricted operator area tape around the arena (yellow/black floor lines)
    tape_col = (0.88, 0.72, 0.12, 1.0)
    make_box(root, "op_tape_n", (ARENA_LENGTH + 1.4, 0.04, 0.004), pos=(0, ARENA_HALF_W + 0.65, -0.088), color=tape_col)
    make_box(root, "op_tape_s", (ARENA_LENGTH + 1.4, 0.04, 0.004), pos=(0, -(ARENA_HALF_W + 0.65), -0.088), color=tape_col)
    make_box(root, "op_tape_w", (0.04, ARENA_WIDTH + 1.3, 0.004), pos=(-(ARENA_HALF_L + 0.7), 0, -0.088), color=tape_col)
    make_box(root, "op_tape_e", (0.04, ARENA_WIDTH + 1.3, 0.004), pos=(ARENA_HALF_L + 0.7, 0, -0.088), color=tape_col)

    # Referee table beside the arena
    make_box(root, "ref_table", (1.2, 0.55, 0.04), pos=(0, ARENA_HALF_W + 1.15, 0.52), color=(0.24, 0.26, 0.32, 1.0))
    for lx in (-0.54, 0.54):
        for ly in (-0.22, 0.22):
            make_box(
                root,
                f"ref_leg_{lx}_{ly}",
                (0.04, 0.04, 0.62),
                pos=(lx, ARENA_HALF_W + 1.15 + ly, 0.21),
                color=(0.14, 0.15, 0.18, 1.0),
            )

    # 2. Raised wooden base platform + Matte White 10x6 ft Arena Floor (top exactly at z = 0)
    make_box(
        root,
        "arena_plinth",
        (ARENA_LENGTH + 0.16, ARENA_WIDTH + 0.16, 0.07),
        pos=(0, 0, -0.055),
        color=(0.48, 0.36, 0.24, 1.0),
    )
    make_box(
        root,
        "arena_board",
        (ARENA_LENGTH, ARENA_WIDTH, 0.02),
        pos=(0, 0, -0.01),
        color=(1.0, 1.0, 1.0, 1.0),
        tex=textures.get("arena_floor"),
    )

    # 3. 5-inch vertical walls with raw wood top rim + competition banners
    wt = 0.036  # Visual wall thickness
    wh = WALL_HEIGHT
    banner_tex = textures.get("wall_banner")
    wood_rim = (0.72, 0.56, 0.38, 1.0)
    white_wall = (0.95, 0.96, 0.98, 1.0)

    # North (+Y) and South (-Y) side walls
    for side_name, sy in (("north", ARENA_HALF_W + wt * 0.5), ("south", -(ARENA_HALF_W + wt * 0.5))):
        make_box(
            root,
            f"wall_{side_name}",
            (ARENA_LENGTH + wt * 2, wt, wh),
            pos=(0, sy, wh * 0.5),
            color=white_wall,
            tex=banner_tex,
        )
        make_box(
            root,
            f"rim_{side_name}",
            (ARENA_LENGTH + wt * 2, wt + 0.006, 0.012),
            pos=(0, sy, wh + 0.006),
            color=wood_rim,
        )

    # West (-X, Team A goal) and East (+X, Team B goal) end walls split around 18-inch goal cutout.
    # Group West wall panels & goal-box shell under "west_near_wall_fade" so Goalpost Eye-Level
    # mode can smoothly fade the near wall to translucent glass when the ball approaches Team A's wall.
    west_fade_group = root.attachNewNode("west_near_wall_fade")
    wing_len = ARENA_HALF_W - GOAL_HALF_W
    for end_name, sx, team_col in (
        ("west", -(ARENA_HALF_L + wt * 0.5), (0.14, 0.42, 0.88, 1.0)),
        ("east", ARENA_HALF_L + wt * 0.5, (0.12, 0.56, 0.28, 1.0)),
    ):
        wall_parent = west_fade_group if end_name == "west" else root
        for y_sign in (-1.0, 1.0):
            wy = y_sign * (GOAL_HALF_W + wing_len * 0.5)
            make_box(
                wall_parent,
                f"end_{end_name}_{y_sign}",
                (wt, wing_len, wh),
                pos=(sx, wy, wh * 0.5),
                color=white_wall,
            )
            make_box(
                root,
                f"end_rim_{end_name}_{y_sign}",
                (wt + 0.006, wing_len, 0.012),
                pos=(sx, wy, wh + 0.006),
                color=wood_rim,
            )

        # Goal frame crossbar (at 6 inches = GOAL_HEIGHT) + side posts
        sign_x = -1.0 if end_name == "west" else 1.0
        post_x = sign_x * (ARENA_HALF_L + 0.018)
        for y_sign in (-1.0, 1.0):
            make_box(
                root,
                f"goal_post_{end_name}_{y_sign}",
                (0.036, 0.024, GOAL_HEIGHT + 0.015),
                pos=(post_x, y_sign * (GOAL_HALF_W + 0.012), (GOAL_HEIGHT + 0.015) * 0.5),
                color=team_col,
            )
        make_box(
            root,
            f"goal_crossbar_{end_name}",
            (0.042, GOAL_WIDTH + 0.048, 0.026),
            pos=(post_x, 0, GOAL_HEIGHT + 0.013),
            color=team_col,
        )

        # Recessed dark wooden goal box behind slot cutout (like the video)
        box_cx = sign_x * (ARENA_HALF_L + GOAL_DEPTH * 0.5)
        dark_wood = (0.16, 0.13, 0.11, 1.0)
        # Floor of goal box
        make_box(root, f"gbox_floor_{end_name}", (GOAL_DEPTH, GOAL_WIDTH, 0.02), pos=(box_cx, 0, -0.01), color=(0.22, 0.22, 0.24, 1.0))
        # Back wall of goal box + subtle inner net grid ribs
        back_x = sign_x * (ARENA_HALF_L + GOAL_DEPTH + 0.015)
        make_box(
            wall_parent,
            f"gbox_back_{end_name}",
            (0.03, GOAL_WIDTH + 0.04, GOAL_HEIGHT + 0.02),
            pos=(back_x, 0, (GOAL_HEIGHT + 0.02) * 0.5),
            color=dark_wood,
        )
        net_x = sign_x * (ARENA_HALF_L + GOAL_DEPTH - 0.002)
        net_col = (0.42, 0.45, 0.50, 1.0)
        for ni in range(-3, 4):
            ny = ni * (GOAL_WIDTH / 8.0)
            make_box(wall_parent, f"gnet_v_{end_name}_{ni}", (0.004, 0.004, GOAL_HEIGHT), pos=(net_x, ny, GOAL_HEIGHT * 0.5), color=net_col)
        for nz in (0.04, 0.08, 0.12):
            make_box(wall_parent, f"gnet_h_{end_name}_{nz:.2f}", (0.004, GOAL_WIDTH - 0.01, 0.004), pos=(net_x, 0.0, nz), color=net_col)
        # Side walls of goal box
        for y_sign in (-1.0, 1.0):
            make_box(
                wall_parent,
                f"gbox_side_{end_name}_{y_sign}",
                (GOAL_DEPTH, 0.025, GOAL_HEIGHT + 0.02),
                pos=(box_cx, y_sign * (GOAL_HALF_W + 0.0125), (GOAL_HEIGHT + 0.02) * 0.5),
                color=dark_wood,
            )
        # Roof of goal box
        make_box(
            wall_parent,
            f"gbox_roof_{end_name}",
            (GOAL_DEPTH + 0.03, GOAL_WIDTH + 0.04, 0.018),
            pos=(box_cx, 0, GOAL_HEIGHT + 0.018),
            color=(0.20, 0.22, 0.26, 1.0),
        )

    return root


def build_ball_visual(parent: NodePath, textures: Dict[str, Texture]) -> NodePath:
    return make_sphere(
        parent,
        "soccer_ball",
        BALL_RADIUS,
        rings=16,
        sectors=24,
        color=(1.0, 1.0, 1.0, 1.0),
        tex=textures.get("ball"),
    )


def build_ball_xray_ring(parent: NodePath) -> NodePath:
    """Glowing through-wall locator ring rendered around the ball near Team A's wall in Eye-Level mode."""
    inner_r = BALL_RADIUS + 0.016
    outer_r = BALL_RADIUS + 0.038
    segments = 32
    vformat = GeomVertexFormat.get_v3n3t2()
    vdata = GeomVertexData("ball_xray_ring", vformat, Geom.UH_static)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UH_static)

    for i in range(segments + 1):
        ang = 2.0 * math.pi * i / segments
        ca, sa = math.cos(ang), math.sin(ang)
        vw.addData3f(inner_r * ca, inner_r * sa, 0.0)
        nw.addData3f(0.0, 0.0, 1.0)
        tw.addData2f(0.0, i / segments)
        vw.addData3f(outer_r * ca, outer_r * sa, 0.0)
        nw.addData3f(0.0, 0.0, 1.0)
        tw.addData2f(1.0, i / segments)

    for i in range(segments):
        i0 = i * 2
        i1 = i0 + 1
        i2 = i0 + 2
        i3 = i0 + 3
        tris.addVertices(i0, i1, i3)
        tris.addVertices(i0, i3, i2)

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode("ball_xray_ring")
    node.addGeom(geom)
    np = parent.attachNewNode(node)
    np.setColor(1.0, 0.86, 0.16, 1.0)
    np.setLightOff(1)
    np.setTransparency(TransparencyAttrib.MAlpha)
    np.setDepthTest(False)
    np.setDepthWrite(False)
    np.setBin("fixed", 45)
    np.setTwoSided(True)
    np.hide()
    return np


def make_trapezoid_prism(
    parent: NodePath,
    name: str,
    x_back: float,
    x_front: float,
    width: float,
    z_bot: float,
    z_back_top: float,
    z_front_top: float,
    color: Tuple[float, float, float, float] = (0.2, 0.4, 0.85, 1.0),
    tex: Texture | None = None,
) -> NodePath:
    """Create a sleek sloped combat-bot prism (tall at x_back, low sloped nose at x_front)."""
    hy = width * 0.5
    vformat = GeomVertexFormat.get_v3n3t2()
    vdata = GeomVertexData(name, vformat, Geom.UH_static)
    vw = GeomVertexWriter(vdata, "vertex")
    nw = GeomVertexWriter(vdata, "normal")
    tw = GeomVertexWriter(vdata, "texcoord")
    tris = GeomTriangles(Geom.UH_static)

    blb = (x_back, -hy, z_bot)
    brb = (x_back, hy, z_bot)
    flb = (x_front, -hy, z_bot)
    frb = (x_front, hy, z_bot)
    blt = (x_back, -hy, z_back_top)
    brt = (x_back, hy, z_back_top)
    flt = (x_front, -hy, z_front_top)
    frt = (x_front, hy, z_front_top)

    idx = 0

    def add_quad(a, b, c, d, n):
        nonlocal idx
        e1 = Vec3(b[0] - a[0], b[1] - a[1], b[2] - a[2])
        e2 = Vec3(c[0] - a[0], c[1] - a[1], c[2] - a[2])
        quad = (a, b, c, d) if e1.cross(e2).dot(Vec3(*n)) >= 0 else (a, d, c, b)
        for pt, uv in zip(quad, ((0, 0), (1, 0), (1, 1), (0, 1))):
            vw.addData3f(*pt)
            nw.addData3f(*n)
            tw.addData2f(*uv)
        tris.addVertices(idx, idx + 1, idx + 2)
        tris.addVertices(idx, idx + 2, idx + 3)
        idx += 4

    slope_n = Vec3(z_back_top - z_front_top, 0.0, x_front - x_back)
    slope_n.normalize()
    add_quad(blt, flt, frt, brt, (slope_n.x, slope_n.y, slope_n.z))  # Sloped top armor
    add_quad(brb, frb, flb, blb, (0, 0, -1))                         # Bottom
    add_quad(brb, blb, blt, brt, (-1, 0, 0))                         # Back face
    add_quad(flb, frb, frt, flt, (1, 0, 0))                          # Front nose lip
    add_quad(blb, flb, flt, blt, (0, -1, 0))                         # Right (-Y) side
    add_quad(frb, brb, brt, frt, (0, 1, 0))                          # Left (+Y) side

    geom = Geom(vdata)
    geom.addPrimitive(tris)
    node = GeomNode(name)
    node.addGeom(geom)
    np = parent.attachNewNode(node)
    np.setColor(*color)
    if tex is not None:
        np.setTexture(tex, 1)
    return np


def _build_detailed_wheel(
    parent: NodePath,
    name: str,
    pos: Tuple[float, float, float],
    wheel_r: float,
    wheel_w: float,
    rim_col: Tuple[float, float, float, float],
    metal_col: Tuple[float, float, float, float],
) -> NodePath:
    """Build a chunky rubber-treaded 5-spoke hobby wheel that rolls cleanly around the Y-axle."""
    pivot = parent.attachNewNode(name)
    pivot.setPos(*pos)

    # Outer black rubber tire body
    make_cylinder(pivot, "tire_core", wheel_r * 0.94, wheel_w, axis="y", segments=20, color=(0.08, 0.08, 0.10, 1.0))

    # 12 raised rubber tread lugs around the circumference (makes spin clearly visible!)
    num_lugs = 12
    for i in range(num_lugs):
        ang = 2.0 * math.pi * i / num_lugs
        lx = math.cos(ang) * (wheel_r * 0.94)
        lz = math.sin(ang) * (wheel_r * 0.94)
        lug = make_box(
            pivot,
            f"lug_{i}",
            (0.0055, wheel_w * 0.96, 0.0045),
            pos=(lx, 0.0, lz),
            color=(0.14, 0.14, 0.17, 1.0),
        )
        # Rotate lug tangent to wheel circumference around Y-axis (Roll)
        lug.setR(math.degrees(-ang) + 90.0)

    # Recessed dark inner wheel well + colored alloy rim ring
    make_cylinder(pivot, "rim_bg", wheel_r * 0.64, wheel_w + 0.002, axis="y", segments=16, color=(0.16, 0.17, 0.20, 1.0))
    make_cylinder(pivot, "rim_lip", wheel_r * 0.56, wheel_w + 0.003, axis="y", segments=16, color=rim_col)

    # 5 angled alloy spokes + bright steel hex hub nut
    for s in range(5):
        sp_deg = s * 72.0
        spoke = make_box(
            pivot,
            f"spoke_{s}",
            (wheel_r * 1.05, wheel_w + 0.005, 0.0045),
            color=metal_col,
        )
        spoke.setR(sp_deg)
    make_cylinder(pivot, "hub_nut", wheel_r * 0.18, wheel_w + 0.008, axis="y", segments=8, color=(0.82, 0.85, 0.88, 1.0))
    return pivot


def build_bot_visual(
    parent: NodePath,
    cfg: BotConfig,
    textures: Dict[str, Texture],
    name_prefix: str = "bot",
) -> Tuple[NodePath, List[NodePath], NodePath]:
    """Build an authentic low-slung 4WD RC Combat-Style SoccerBot matching real competition bots.

    Bot local coordinates:
      +X = forward (front bracket faces +X)
      +Y = left
      +Z = up
    Returns (root_np, wheel_nps, status_led_np).
    """
    root = parent.attachNewNode(f"{name_prefix}_visual")
    r, g, b = cfg.rgb()
    body_col = (r, g, b, 1.0)
    dark_col = (0.11, 0.12, 0.15, 1.0)
    carbon_col = (0.18, 0.20, 0.24, 1.0)
    if cfg.material == "steel":
        metal_col = (0.58, 0.62, 0.68, 1.0)
    elif cfg.material == "acrylic":
        metal_col = (0.90, 0.93, 0.97, 1.0)
    else:
        metal_col = (0.80, 0.84, 0.89, 1.0)
    accent_col = (min(1.0, r * 1.30 + 0.12), min(1.0, g * 1.30 + 0.12), min(1.0, b * 1.30 + 0.12), 1.0)

    L = cfg.chassis_length_cm * CM_TO_M
    W = cfg.chassis_width_cm * CM_TO_M
    H = cfg.chassis_height_cm * CM_TO_M

    wheel_r = (cfg.wheel_diameter_cm * 0.5) * CM_TO_M
    wheel_w = max(0.020, min(0.028, wheel_r * 0.76))
    inner_w = max(0.082, W - wheel_w * 2.25)
    base_z = max(0.010, wheel_r * 0.34)
    cowl_peak_z = max(base_z + 0.036, min(H * 0.80, H - 0.016))
    nose_z = max(base_z + 0.014, min(cowl_peak_z - 0.012, cfg.bracket_height_cm * CM_TO_M * 0.72))

    # 1. Low flat aluminum/acrylic baseplate chassis (sits ~1.1 cm off the board)
    make_box(root, "baseplate", (L, inner_w + 0.012, 0.007), pos=(0, 0, base_z), color=dark_col)
    # Brushed steel lower skid rail
    make_box(root, "skid_rail", (L * 0.92, inner_w * 0.75, 0.004), pos=(0, 0, base_z - 0.003), color=(0.32, 0.34, 0.38, 1.0))

    # 2. Four visible cylindrical 12-24V geared DC motors bolted along left & right baseplate edges
    wx_off = L * 0.30
    wy_off = inner_w * 0.5 + wheel_w * 0.62
    for mx in (wx_off, -wx_off):
        for my_sign in (1.0, -1.0):
            # Metallic cylindrical motor can extending inward toward chassis center
            make_cylinder(
                root,
                f"motor_can_{mx:.2f}_{my_sign}",
                radius=0.0145,
                length=inner_w * 0.44,
                axis="y",
                segments=12,
                pos=(mx, my_sign * (inner_w * 0.26), wheel_r),
                color=(0.66, 0.69, 0.74, 1.0),
            )
            # Dark planetary gearbox collar + brass motor mount bracket
            make_cylinder(
                root,
                f"gearbox_{mx:.2f}_{my_sign}",
                radius=0.0155,
                length=0.014,
                axis="y",
                segments=12,
                pos=(mx, my_sign * (inner_w * 0.48), wheel_r),
                color=dark_col,
            )
            # Steel axle shaft into wheel hub
            make_cylinder(
                root,
                f"axle_{mx:.2f}_{my_sign}",
                radius=0.0045,
                length=0.020,
                axis="y",
                segments=8,
                pos=(mx, my_sign * (inner_w * 0.54), wheel_r),
                color=metal_col,
            )

    # 3. Sleek sloped combat-bot front cowl armor (recessed slightly at nose when wedge has inward ball pocket)
    cowl_front_x = L * 0.50
    if cfg.bracket_shape == "wedge" and cfg.pocket_depth_cm > 0.2:
        # Carve front cowl back gently if pocket extends inward past front_x
        inward_cut = max(0.0, (cfg.pocket_depth_cm - cfg.bracket_depth_cm) * CM_TO_M)
        cowl_front_x = L * 0.50 - inward_cut

    make_trapezoid_prism(
        root,
        "sloped_front_cowl",
        x_back=-L * 0.05,
        x_front=cowl_front_x,
        width=inner_w * 0.98,
        z_bot=base_z + 0.004,
        z_back_top=cowl_peak_z,
        z_front_top=nose_z,
        color=body_col,
        tex=textures.get("chassis"),
    )
    # Center carbon/white racing stripe running down the sloped hood
    make_trapezoid_prism(
        root,
        "hood_stripe",
        x_back=-L * 0.03,
        x_front=cowl_front_x - 0.004,
        width=inner_w * 0.24,
        z_bot=nose_z,
        z_back_top=cowl_peak_z + 0.003,
        z_front_top=nose_z + 0.003,
        color=accent_col,
    )

    # 4. Rear armored electronics shroud (lower stepped deck so LiPo & motor drivers are visible!)
    rear_deck_z = base_z + 0.034
    make_box(
        root,
        "rear_bay_box",
        (L * 0.44, inner_w * 0.96, 0.030),
        pos=(-L * 0.27, 0, base_z + 0.019),
        color=carbon_col,
    )
    # Side wheel-arch armor skirts protecting front & rear flanks
    for sy in (-1.0, 1.0):
        make_box(
            root,
            f"side_skirt_{sy}",
            (L * 0.88, 0.007, 0.024),
            pos=(0.0, sy * (inner_w * 0.49), base_z + 0.016),
            color=body_col,
        )

    # 5. Swept-back aggressive combat side fins (iconic look from the YouTube video & thumbnail!)
    fin_len = L * 0.46
    fin_h = max(0.032, H - cowl_peak_z + 0.018)
    for sy in (-1.0, 1.0):
        fin_np = make_trapezoid_prism(
            root,
            f"swept_fin_{sy}",
            x_back=-L * 0.48,
            x_front=-L * 0.02,
            width=0.007,
            z_bot=rear_deck_z - 0.004,
            z_back_top=cowl_peak_z + fin_h * 0.72,
            z_front_top=cowl_peak_z + 0.004,
            color=body_col,
        )
        fin_np.setY(sy * (inner_w * 0.45))
        # Bright metallic top trim on swept fin
        trim_np = make_trapezoid_prism(
            root,
            f"swept_fin_trim_{sy}",
            x_back=-L * 0.47,
            x_front=-L * 0.04,
            width=0.009,
            z_bot=cowl_peak_z + 0.002,
            z_back_top=cowl_peak_z + fin_h * 0.75,
            z_front_top=cowl_peak_z + 0.008,
            color=accent_col,
        )
        trim_np.setY(sy * (inner_w * 0.45))
        # Anodized rear standoff pillar
        make_cylinder(
            root,
            f"standoff_{sy}",
            0.0032,
            0.034,
            axis="z",
            segments=8,
            pos=(-L * 0.42, sy * (inner_w * 0.38), rear_deck_z + 0.016),
            color=metal_col,
        )

    # 6. Exposed rear competition electronics: 4S LiPo battery, XT60 power leads, BTS7960 heatsinks, receiver
    # Shrink-wrapped LiPo pack
    make_box(root, "lipo_pack", (L * 0.30, inner_w * 0.56, 0.022), pos=(-L * 0.28, 0, rear_deck_z + 0.011), color=(0.10, 0.14, 0.24, 1.0))
    make_box(root, "lipo_strap", (0.014, inner_w * 0.60, 0.024), pos=(-L * 0.28, 0, rear_deck_z + 0.011), color=(0.96, 0.80, 0.08, 1.0))
    # Red & Black silicone battery wires + yellow XT60 connector
    make_box(root, "wire_red", (0.024, 0.005, 0.005), pos=(-L * 0.14, 0.014, rear_deck_z + 0.018), color=(0.90, 0.15, 0.12, 1.0))
    make_box(root, "wire_blk", (0.024, 0.005, 0.005), pos=(-L * 0.14, -0.014, rear_deck_z + 0.018), color=(0.10, 0.10, 0.12, 1.0))
    make_box(root, "xt60_plug", (0.014, 0.016, 0.009), pos=(-L * 0.12, 0.0, rear_deck_z + 0.018), color=(0.96, 0.80, 0.08, 1.0))

    # Dual BTS7960 motor driver heatsinks peeking behind the sloped cowl crest
    make_box(root, "pcb_board", (0.036, inner_w * 0.66, 0.006), pos=(-L * 0.07, 0, cowl_peak_z + 0.002), color=(0.08, 0.42, 0.20, 1.0))
    for hx in (-0.010, 0.0, 0.010):
        make_box(root, f"heatsink_{hx}", (0.0035, inner_w * 0.44, 0.013), pos=(-L * 0.07 + hx, 0, cowl_peak_z + 0.009), color=metal_col)

    # Dual FlySky/ESP32 V-antennas + glowing voltage/health status LED
    for sy, tilt in ((1.0, 18.0), (-1.0, -18.0)):
        ant = make_cylinder(
            root,
            f"antenna_{sy}",
            0.0018,
            0.068,
            axis="z",
            segments=8,
            pos=(-L * 0.40, sy * (inner_w * 0.22), rear_deck_z + 0.042),
            color=dark_col,
        )
        ant.setP(tilt)
    status_led = make_sphere(root, "status_led", 0.0075, rings=8, sectors=10, color=(0.2, 1.0, 0.35, 1.0))
    status_led.setPos(-L * 0.06, -inner_w * 0.30, cowl_peak_z + 0.012)
    status_led.setLightOff(1)

    # Rear "NO REAR-HIT" hazard bumper bar (clearly marks the rulebook rear foul zone)
    make_box(
        root,
        "rear_zone_bar",
        (0.010, inner_w * 0.90, 0.014),
        pos=(-L * 0.50 - 0.005, 0, base_z + 0.018),
        color=(0.96, 0.24, 0.14, 1.0),
    )

    # 7. Four detailed 66mm treaded 5-spoke hobby wheels (indices 0,2=Left +Y; 1,3=Right -Y)
    wheel_nps: List[NodePath] = []
    for wx in (wx_off, -wx_off):
        for wy in (wy_off, -wy_off):
            w_pivot = _build_detailed_wheel(
                root,
                f"wheel_{wx:.2f}_{wy:.2f}",
                (wx, wy, wheel_r),
                wheel_r,
                wheel_w,
                accent_col,
                metal_col,
            )
            wheel_nps.append(w_pivot)

    # 8. Competition Front Bracket matching rulebook specs (length <= 20 cm, Theta >= 90 deg)
    _attach_bracket_visual(root, cfg, L, W, H, nose_z, body_col, metal_col, dark_col)

    return root, wheel_nps, status_led


def _attach_bracket_visual(
    root: NodePath,
    cfg: BotConfig,
    L: float,
    W: float,
    H: float,
    nose_z: float,
    body_col: Tuple[float, float, float, float],
    metal_col: Tuple[float, float, float, float],
    dark_col: Tuple[float, float, float, float],
) -> None:
    """Attach the chosen realistic sheet-metal/acrylic front bracket at +X face of the chassis."""
    front_x = L * 0.5
    b_len = cfg.bracket_length_cm * CM_TO_M
    prot = cfg.bracket_depth_cm * CM_TO_M
    bh = cfg.bracket_height_cm * CM_TO_M
    gap_m = cfg.bracket_gap_cm * CM_TO_M
    pocket_d = cfg.pocket_depth_cm * CM_TO_M
    flare_deg = max(0.0, cfg.bracket_angle_deg - 90.0)
    flare_rad = math.radians(flare_deg)
    z_floor = cfg.bracket_clearance_cm * CM_TO_M
    bz = z_floor + bh * 0.5

    if cfg.bracket_shape == "wedge":
        # Low Flat Wedge with adjustable height, clearance, ball gap, inward pocket, AND flared cheeks (Theta >= 90 deg)
        w_span = min(W, max(0.135, b_len))
        tip_x = front_x + prot
        pocket_half_w = min(w_span * 0.42, max(0.036, gap_m * 0.5))
        cheek_w = max(0.018, (w_span * 0.5) - pocket_half_w)
        cheek_flare = flare_deg * 0.60  # Smoothly splays left/right cheeks outward from 0 deg (90°) up to 36 deg (150°)

        if pocket_d <= 0.003:
            # Solid flush flat wedge with swept side angle controlled by Theta
            make_trapezoid_prism(
                root,
                "wedge_solid",
                x_back=front_x - 0.005,
                x_front=tip_x,
                width=w_span,
                z_bot=z_floor,
                z_back_top=z_floor + bh,
                z_front_top=z_floor + min(0.014, bh * 0.34),
                color=body_col,
            )
            make_box(root, "wedge_lip", (0.009, w_span + 0.003, 0.005), pos=(tip_x - 0.002, 0, z_floor + 0.0025), color=metal_col)
        else:
            # Left & Right sloped wedge cheeks pivoting outward by cheek_flare around their rear inner corner!
            pocket_back_x = tip_x - pocket_d
            cheek_back_x = min(front_x - 0.004, pocket_back_x - 0.008)
            cheek_len = tip_x - cheek_back_x
            front_lip_z = z_floor + min(0.015, bh * 0.35)
            for sy in (-1.0, 1.0):
                # Pivot node sits at rear of cheek so rotating H flares the front tip outward cleanly
                piv = root.attachNewNode(f"wedge_cheek_piv_{sy}")
                piv.setPos(cheek_back_x, sy * (pocket_half_w + cheek_w * 0.5), 0.0)
                piv.setH(sy * cheek_flare)
                make_trapezoid_prism(
                    piv,
                    f"wedge_cheek_{sy}",
                    x_back=0.0,
                    x_front=cheek_len,
                    width=cheek_w,
                    z_bot=z_floor,
                    z_back_top=z_floor + bh,
                    z_front_top=front_lip_z,
                    color=body_col,
                )
                make_box(
                    piv,
                    f"wedge_lip_{sy}",
                    (0.009, cheek_w + 0.002, 0.005),
                    pos=(cheek_len - 0.002, 0.0, z_floor + 0.0025),
                    color=metal_col,
                )
                # Compact outer side gusset attached directly to cheek pivot so it stays flush at any angle
                gus = make_trapezoid_prism(
                    piv,
                    f"wedge_gusset_{sy}",
                    x_back=0.0,
                    x_front=max(0.015, cheek_len - 0.004),
                    width=0.006,
                    z_bot=z_floor,
                    z_back_top=z_floor + bh,
                    z_front_top=z_floor + min(0.016, bh * 0.38),
                    color=dark_col,
                )
                gus.setY(sy * (cheek_w * 0.5))

            # Sleek recessed inward pocket backstop plate matching customizable ball gap
            backstop_h = max(0.022, bh * 0.80)
            make_box(
                root,
                "pocket_backstop",
                (0.008, pocket_half_w * 2.0, backstop_h),
                pos=(pocket_back_x - 0.004, 0.0, z_floor + backstop_h * 0.5),
                color=dark_col,
            )

    elif cfg.bracket_shape == "u_cradle":
        # Authentic bolted U/C ball-cradle fork with editable ball gap AND full angle flare (Theta >= 90 deg)
        mouth_half = min(W * 0.46, max(0.036, gap_m * 0.5))
        for sy in (-1.0, 1.0):
            make_box(
                root,
                f"cradle_mount_{sy}",
                (0.016, 0.012, 0.014),
                pos=(front_x + 0.004, sy * (mouth_half * 0.65), z_floor + 0.012),
                color=dark_col,
            )
        make_box(
            root,
            "cradle_back",
            (0.008, mouth_half * 2.0 + 0.014, bh),
            pos=(front_x + 0.012, 0, bz),
            color=metal_col,
        )
        arm_len = prot
        for sy in (-1.0, 1.0):
            cx = front_x + 0.012 + math.cos(flare_rad) * (arm_len * 0.5)
            cy = sy * (mouth_half + math.sin(flare_rad) * (arm_len * 0.5))
            make_box(
                root,
                f"cradle_arm_{sy}",
                (arm_len, 0.009, bh),
                pos=(cx, cy, bz),
                hpr=(sy * flare_deg, 0, 0),
                color=body_col,
            )
            make_box(
                root,
                f"cradle_tip_{sy}",
                (0.008, 0.011, bh + 0.002),
                pos=(
                    front_x + 0.012 + math.cos(flare_rad) * arm_len,
                    sy * (mouth_half + math.sin(flare_rad) * arm_len),
                    bz,
                ),
                hpr=(sy * flare_deg, 0, 0),
                color=metal_col,
            )

    elif cfg.bracket_shape == "v_scoop":
        # Wide flared aluminum V-scoop wings responding smoothly to BOTH bracket_gap_cm AND full Theta (90-150 deg)
        wing_len = max(0.055, min(prot * 1.45, b_len * 0.45))
        throat_half = min(W * 0.42, max(0.036, gap_m * 0.5))
        eff_flare = flare_deg  # Direct 1:1 response across entire 90..150 deg range!
        rad = math.radians(eff_flare)
        make_box(root, "v_center", (0.012, throat_half * 2.0 + 0.008, bh), pos=(front_x + 0.008, 0, bz), color=metal_col)
        for sy in (-1.0, 1.0):
            cx = front_x + 0.010 + math.cos(rad) * (wing_len * 0.5)
            cy = sy * (throat_half + math.sin(rad) * (wing_len * 0.5))
            make_box(
                root,
                f"v_wing_{sy}",
                (wing_len, 0.008, bh),
                pos=(cx, cy, bz),
                hpr=(sy * eff_flare, 0, 0),
                color=body_col,
            )
            make_box(
                root,
                f"v_trim_{sy}",
                (wing_len, 0.010, 0.007),
                pos=(cx, cy, z_floor + 0.004),
                hpr=(sy * eff_flare, 0, 0),
                color=metal_col,
            )

    else:
        # Heavy Reinforced Aluminum Bumper supporting BOTH editable ball gap AND swept wing angle (Theta >= 90 deg)
        span = min(W + 0.01, max(0.14, b_len))
        sweep_deg = flare_deg * 0.50
        if pocket_d > 0.005:
            pocket_half_w = min(span * 0.42, max(0.036, gap_m * 0.5))
            side_w = max(0.018, span * 0.5 - pocket_half_w)
            for sy in (-1.0, 1.0):
                cy = sy * (pocket_half_w + side_w * 0.5)
                make_box(root, f"bumper_wing_{sy}", (prot, side_w, bh), pos=(front_x + prot * 0.5, cy, bz), hpr=(sy * sweep_deg, 0, 0), color=body_col)
                make_box(root, f"bumper_face_{sy}", (0.008, side_w, bh), pos=(front_x + prot + 0.002, cy, bz), hpr=(sy * sweep_deg, 0, 0), color=metal_col)
            make_box(
                root,
                "bumper_pocket_back",
                (0.010, pocket_half_w * 2.0 + 0.008, bh),
                pos=(front_x + prot - pocket_d, 0.0, bz),
                color=metal_col,
            )
        else:
            half_s = span * 0.5
            for sy in (-1.0, 1.0):
                make_cylinder(
                    root,
                    f"bumper_strut_{sy}",
                    0.007,
                    prot * 0.9,
                    axis="x",
                    segments=10,
                    pos=(front_x + prot * 0.42, sy * (span * 0.30), bz),
                    color=dark_col,
                )
                make_box(
                    root,
                    f"bumper_plate_{sy}",
                    (0.014, half_s, bh),
                    pos=(front_x + prot, sy * (half_s * 0.5), bz),
                    hpr=(-sy * sweep_deg * 0.65, 0, 0),
                    color=body_col,
                )
