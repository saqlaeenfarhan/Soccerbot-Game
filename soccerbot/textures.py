"""Procedural high-resolution competition textures built with Pillow for Panda3D."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import numpy as np
from panda3d.core import Filename, SamplerState, Texture
from PIL import Image, ImageDraw, ImageFont

from .constants import (
    ARENA_LENGTH,
    ARENA_WIDTH,
    CENTER_CIRCLE_RADIUS,
    CREASE_RADIUS,
    GOAL_WIDTH,
    START_OFFSET_X,
)


def _get_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/calibrib.ttf",
        "arial.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _make_arena_floor(path: Path) -> None:
    """Matte off-white competition board (10x6 ft) with crisp Robo Soccer markings."""
    w, h = 2048, 1228
    # Subtle matte PVC/painted plywood grain
    rng = np.random.default_rng(12)
    base = np.full((h, w, 3), 241, dtype=np.int16)
    noise = rng.integers(-4, 5, size=(h, w, 1))
    arr = np.clip(base + noise, 228, 250).astype(np.uint8)
    # Subtle off-white warmth
    arr[:, :, 0] = np.clip(arr[:, :, 0].astype(np.int16) + 2, 0, 255).astype(np.uint8)
    arr[:, :, 2] = np.clip(arr[:, :, 2].astype(np.int16) - 3, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)

    px_per_m_x = w / ARENA_LENGTH
    px_per_m_y = h / ARENA_WIDTH
    cx, cy = w // 2, h // 2

    # Subtle board panel seam down the center (like real plywood competition boards)
    draw.line([(cx, 0), (cx, h)], fill=(210, 210, 214), width=5)

    # Subtle rubber tire scuff arcs near midfield for competition authenticity
    for _ in range(28):
        x0 = int(rng.integers(int(w * 0.18), int(w * 0.82)))
        y0 = int(rng.integers(int(h * 0.15), int(h * 0.85)))
        dx = int(rng.integers(-65, 65))
        dy = int(rng.integers(-45, 45))
        draw.line([(x0, y0), (x0 + dx, y0 + dy)], fill=(226, 227, 230), width=4)

    line_col = (24, 26, 30)
    lw = 8

    # Perimeter inset boundary line + subtle corner quadrant arcs
    pad = 26
    draw.rectangle([pad, pad, w - pad, h - pad], outline=line_col, width=lw)
    ca = 46
    draw.arc([pad - ca, pad - ca, pad + ca, pad + ca], start=0, end=90, fill=line_col, width=5)
    draw.arc([w - pad - ca, pad - ca, w - pad + ca, pad + ca], start=90, end=180, fill=line_col, width=5)
    draw.arc([pad - ca, h - pad - ca, pad + ca, h - pad + ca], start=270, end=360, fill=line_col, width=5)
    draw.arc([w - pad - ca, h - pad - ca, w - pad + ca, h - pad + ca], start=180, end=270, fill=line_col, width=5)

    # Halfway line
    draw.line([(cx, pad), (cx, h - pad)], fill=line_col, width=lw)

    # Center circle & kickoff spot
    cr_x = int(CENTER_CIRCLE_RADIUS * px_per_m_x)
    cr_y = int(CENTER_CIRCLE_RADIUS * px_per_m_y)
    draw.ellipse([cx - cr_x, cy - cr_y, cx + cr_x, cy + cr_y], outline=line_col, width=lw)
    draw.ellipse([cx - 14, cy - 14, cx + 14, cy + 14], fill=line_col)

    # Center emblem text
    f_big = _get_font(48)
    f_sub = _get_font(28)
    f_team = _get_font(44)
    draw.text((cx, cy - cr_y // 2 - 12), "ROBO SOCCER", fill=(38, 42, 52), font=f_sub, anchor="mm")
    draw.text((cx, cy + cr_y // 2 + 12), "ARENA 3D", fill=(38, 42, 52), font=f_sub, anchor="mm")

    # Goal creases (D-arcs at left -X for Team A and right +X for Team B)
    gr_x = int(CREASE_RADIUS * px_per_m_x)
    gr_y = int(CREASE_RADIUS * px_per_m_y)
    # Left crease (Team A defends)
    draw.arc([pad - gr_x, cy - gr_y, pad + gr_x, cy + gr_y], start=-90, end=90, fill=(28, 78, 175), width=lw)
    # Right crease (Team B defends)
    draw.arc([w - pad - gr_x, cy - gr_y, w - pad + gr_x, cy + gr_y], start=90, end=270, fill=(22, 128, 62), width=lw)

    # Goal line colored strips
    gh_px = int((GOAL_WIDTH * 0.5) * px_per_m_y)
    draw.rectangle([0, cy - gh_px, pad + 6, cy + gh_px], fill=(36, 98, 210))
    draw.rectangle([w - pad - 6, cy - gh_px, w, cy + gh_px], fill=(28, 150, 72))

    # Team labels inside creases
    draw.text((pad + gr_x // 2, cy - 80), "TEAM A", fill=(32, 74, 165), font=f_team, anchor="mm")
    draw.text((w - pad - gr_x // 2, cy - 80), "TEAM B", fill=(24, 118, 58), font=f_team, anchor="mm")

    # Starting point marks (+/- START_OFFSET_X)
    sx_off = int(START_OFFSET_X * px_per_m_x)
    for sx, col in ((cx - sx_off, (32, 74, 165)), (cx + sx_off, (24, 118, 58))):
        r = 26
        draw.ellipse([sx - r, cy - r, sx + r, cy + r], outline=col, width=6)
        draw.line([(sx - r - 12, cy), (sx + r + 12, cy)], fill=col, width=5)
        draw.line([(sx, cy - r - 12), (sx, cy + r + 12)], fill=col, width=5)

    img.save(path)


def _make_wall_banner(path: Path) -> None:
    """Sponsor/event competition banner lining the 5-inch side walls."""
    w, h = 2048, 256
    img = Image.new("RGB", (w, h), (245, 247, 250))
    draw = ImageDraw.Draw(img)

    # Top & bottom event accent stripes
    draw.rectangle([0, 0, w, 24], fill=(18, 52, 118))
    draw.rectangle([0, h - 22, w, h], fill=(16, 118, 66))

    f_title = _get_font(62)
    f_tag = _get_font(44)
    segments = [
        ("ROBO SOCCER", (18, 52, 118)),
        ("ARENA LEAGUE", (185, 34, 38)),
        ("1V1 CHAMPIONSHIP", (22, 112, 60)),
        ("PRO DIVISION", (18, 76, 148)),
    ]
    seg_w = w // len(segments)
    for i, (label, col) in enumerate(segments):
        x = i * seg_w + seg_w // 2
        draw.text((x, h // 2 - 4), label, fill=col, font=f_title if i < 2 else f_tag, anchor="mm")
        if i > 0:
            draw.line([(i * seg_w, 38), (i * seg_w, h - 38)], fill=(195, 200, 210), width=4)

    img.save(path)


def _make_hall_floor(path: Path) -> None:
    """University auditorium / robotics competition hall tiled floor."""
    w, h = 1024, 1024
    img = Image.new("RGB", (w, h), (58, 63, 72))
    draw = ImageDraw.Draw(img)
    tile = 128
    rng = np.random.default_rng(99)
    for gy in range(0, h, tile):
        for gx in range(0, w, tile):
            shade = int(rng.integers(-5, 6))
            c = (66 + shade, 72 + shade, 82 + shade)
            draw.rectangle([gx + 2, gy + 2, gx + tile - 2, gy + tile - 2], fill=c)
    img.save(path)


def _make_ball_texture(path: Path) -> None:
    """High-contrast competition soccer ball (~7 cm) with dark panel patches so spin pops on white floor."""
    w, h = 512, 256
    rng = np.random.default_rng(55)
    arr = np.clip(244 + rng.integers(-5, 5, size=(h, w, 3)), 232, 252).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    seam_col = (58, 68, 86)
    patch_col = (28, 36, 52)
    accent_col = (224, 152, 24)

    # Crisp dark equator & meridian panel seams so ball stands out clearly on matte white board
    draw.line([(0, h // 2), (w, h // 2)], fill=seam_col, width=6)
    draw.line([(0, h // 2 - 4), (w, h // 2 - 4)], fill=accent_col, width=2)
    for mx in (w // 4, 3 * w // 4):
        draw.line([(mx, 0), (mx, h)], fill=seam_col, width=5)

    # Classic soccer pentagon-style dark slate patches around mid-latitudes & poles for unmistakable 3D spin
    def _draw_pentagon(cx: int, cy: int, r: int) -> None:
        pts = [
            (cx + r * math.cos(math.radians(72 * i - 90)), cy + r * math.sin(math.radians(72 * i - 90)))
            for i in range(5)
        ]
        draw.polygon(pts, fill=patch_col, outline=seam_col)

    for cx in (w // 8, 3 * w // 8, 5 * w // 8, 7 * w // 8):
        _draw_pentagon(cx, h // 2, 22)
    for cx in (w // 4, 3 * w // 4):
        _draw_pentagon(cx, h // 4, 18)
        _draw_pentagon(cx, 3 * h // 4, 18)
    # Polar caps
    draw.rectangle([0, 0, w, 18], fill=patch_col)
    draw.rectangle([0, h - 18, w, h], fill=patch_col)
    img.save(path)


def _make_chassis_texture(path: Path) -> None:
    """Subtle brushed aluminum / carbon diagonal weave for bot chassis."""
    w, h = 256, 256
    arr = np.full((h, w, 3), 220, dtype=np.uint8)
    for y in range(h):
        for x in range(w):
            v = 228 if ((x // 4 + y // 4) % 2 == 0) else 208
            arr[y, x] = (v, v, v)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Corner hex bolts
    for bx, by in ((18, 18), (w - 18, 18), (18, h - 18), (w - 18, h - 18)):
        draw.ellipse([bx - 7, by - 7, bx + 7, by + 7], fill=(130, 135, 145), outline=(70, 75, 82), width=2)
    img.save(path)


TEXTURE_CACHE_VERSION = "v2"


def load_competition_textures(loader, cache_dir: Path) -> Dict[str, Texture]:
    """Generate and load all procedural textures with crisp filtering."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    ver_file = cache_dir / ".version"
    force_regen = (not ver_file.exists()) or (ver_file.read_text(encoding="utf-8").strip() != TEXTURE_CACHE_VERSION)
    builders = {
        "arena_floor": _make_arena_floor,
        "wall_banner": _make_wall_banner,
        "hall_floor": _make_hall_floor,
        "ball": _make_ball_texture,
        "chassis": _make_chassis_texture,
    }
    textures: Dict[str, Texture] = {}
    for name, fn in builders.items():
        fp = cache_dir / f"{name}.png"
        if force_regen or not fp.exists():
            fn(fp)
        tex = loader.loadTexture(Filename.fromOsSpecific(str(fp)))
        if tex is not None:
            tex.setMinfilter(SamplerState.FT_linear_mipmap_linear)
            tex.setMagfilter(SamplerState.FT_linear)
            tex.setAnisotropicDegree(8)
            if name == "hall_floor":
                tex.setWrapU(Texture.WM_repeat)
                tex.setWrapV(Texture.WM_repeat)
            textures[name] = tex
    if force_regen:
        ver_file.write_text(TEXTURE_CACHE_VERSION, encoding="utf-8")
    return textures
