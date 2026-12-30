#!/usr/bin/env python3
"""
Milk Frog (奶蛙) Codex Desktop Pet Spritesheet Generator (v2: 8x11, 1536x2288).

Generates:
  - spritesheet.webp  (1536x2288 RGBA, 8 cols x 11 rows, 192x208 cells)
  - pet.json          (Codex Pets v2 manifest)
  - preview_sheet.png (labeled contact sheet for visual QA)
  - preview_*.gif     (animated GIF previews of key states)
"""

import json
import math
import os
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

# Output grid specification (Codex Pets v2)
CELL_W = 192
CELL_H = 208
COLS = 8
ROWS = 11
SS = 2  # Supersampling factor (384x416 -> 192x208 Lanczos)
W = CELL_W * SS
H = CELL_H * SS

OUT_DIR = Path("/home/huohejing/.gemini/antigravity/scratch/milk-frog-codex-pet/dist")


# ---------------------------------------------------------------------------
# Vector/numpy soft 3D-shaded drawing helpers (operating on RGBA float [0,1])
# ---------------------------------------------------------------------------

def composite_over(dst: np.ndarray, src: np.ndarray):
    """Alpha-composite src (H,W,4) over dst (H,W,4) in-place."""
    sa = src[..., 3:4]
    da = dst[..., 3:4]
    out_a = sa + da * (1.0 - sa)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    dst[..., :3] = (src[..., :3] * sa + dst[..., :3] * da * (1.0 - sa)) / safe_a
    dst[..., 3:4] = out_a


def rgb(r, g, b):
    return np.array([r / 255.0, g / 255.0, b / 255.0], dtype=np.float32)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def make_grid(w=W, h=H):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return xx, yy


XX, YY = make_grid(W, H)


def draw_shaded_sdf(
    canvas: np.ndarray,
    sdf: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    base_col: np.ndarray,
    shadow_col: np.ndarray,
    hi_col: np.ndarray,
    rim_col: np.ndarray = None,
    spec_strength: float = 0.14,
    spec_power: float = 18.0,
    aa: float = 1.6,
    outline_col: np.ndarray = None,
    outline_w: float = 0.0,
):
    """Render a 3D clay-shaded shape defined by signed distance field sdf <= 0."""
    alpha = 1.0 - smoothstep(-aa * 0.5, aa * 0.5, sdf)
    if np.max(alpha) < 1e-4:
        return

    # 3D hemisphere-like normal z from (nx, ny)
    r2 = np.clip(nx * nx + ny * ny, 0.0, 0.99)
    nz = np.sqrt(1.0 - r2)

    # Key light from top-left-front
    lx, ly, lz = -0.42, -0.58, 0.70
    ndotl = np.clip(nx * lx + ny * ly + nz * lz, 0.0, 1.0)

    # Soft wrap diffuse for plush clay look
    wrap = np.clip((nx * lx + ny * ly + nz * lz + 0.35) / 1.35, 0.0, 1.0)

    col = shadow_col[None, None, :] * (1.0 - wrap[..., None]) + base_col[None, None, :] * wrap[..., None]

    # Top-left warm highlight
    hi = smoothstep(0.62, 0.96, ndotl) * 0.35
    col = col * (1.0 - hi[..., None]) + hi_col[None, None, :] * hi[..., None]

    # Specular
    if spec_strength > 0:
        hx, hy, hz = -0.25, -0.35, 0.90
        hnorm = math.sqrt(hx * hx + hy * hy + hz * hz)
        ndoth = np.clip((nx * hx + ny * hy + nz * hz) / hnorm, 0.0, 1.0)
        spec = (ndoth ** spec_power) * spec_strength
        col = col + hi_col[None, None, :] * spec[..., None]

    # Subtle rim light
    if rim_col is not None:
        rim = (1.0 - nz) ** 2.6 * 0.32
        col = col + rim_col[None, None, :] * rim[..., None]

    # Optional soft outline
    if outline_col is not None and outline_w > 0:
        edge_t = smoothstep(-outline_w - aa * 0.5, -outline_w + aa * 0.5, sdf)
        col = col * (1.0 - edge_t[..., None] * 0.55) + outline_col[None, None, :] * (edge_t[..., None] * 0.55)

    src = np.zeros_like(canvas)
    src[..., :3] = np.clip(col, 0.0, 1.0)
    src[..., 3] = alpha
    composite_over(canvas, src)


def rot_coords(x, y, cx, cy, angle_rad):
    dx = x - cx
    dy = y - cy
    ca = math.cos(angle_rad)
    sa = math.sin(angle_rad)
    return dx * ca + dy * sa, -dx * sa + dy * ca


def sdf_ellipse(rx, ry, a, b):
    """Approximate Euclidean SDF for ellipse centered at 0 with radii (a, b)."""
    nx = rx / (a + 1e-6)
    ny = ry / (b + 1e-6)
    d = np.sqrt(nx * nx + ny * ny + 1e-8)
    k = min(a, b)
    return (d - 1.0) * k, nx, ny


def sdf_capsule(x, y, ax, ay, bx, by, r):
    pax = x - ax
    pay = y - ay
    bax = bx - ax
    bay = by - ay
    h = np.clip((pax * bax + pay * bay) / (bax * bax + bay * bay + 1e-6), 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    dist = np.sqrt(dx * dx + dy * dy + 1e-8)
    sdf = dist - r
    nx = dx / (r + 1e-6)
    ny = dy / (r + 1e-6)
    return sdf, np.clip(nx, -0.98, 0.98), np.clip(ny, -0.98, 0.98)


def sdf_round_box(rx, ry, bx, by, r):
    qx = np.abs(rx) - bx + r
    qy = np.abs(ry) - by + r
    ox = np.maximum(qx, 0.0)
    oy = np.maximum(qy, 0.0)
    out = np.sqrt(ox * ox + oy * oy + 1e-8)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    sdf = out + inside - r
    nx = np.clip(rx / (bx + 1e-6), -0.95, 0.95)
    ny = np.clip(ry / (by + 1e-6), -0.95, 0.95)
    return sdf, nx, ny


def draw_soft_ellipse_shadow(canvas, cx, cy, rx, ry, alpha_max=0.22, col=(0.18, 0.14, 0.10)):
    dx = (XX - cx) / (rx + 1e-6)
    dy = (YY - cy) / (ry + 1e-6)
    d2 = dx * dx + dy * dy
    a = alpha_max * np.exp(-d2 * 2.2) * (1.0 - smoothstep(0.85, 1.25, np.sqrt(d2)))
    src = np.zeros_like(canvas)
    src[..., 0] = col[0]
    src[..., 1] = col[1]
    src[..., 2] = col[2]
    src[..., 3] = a
    composite_over(canvas, src)


# ---------------------------------------------------------------------------
# Milk Frog (奶蛙) Procedural 2.5D Rig Renderer
# ---------------------------------------------------------------------------

# Palette matched closely to the user's 奶蛙 reference image
COL_BODY_BASE = rgb(255, 206, 12)
COL_BODY_SHADOW = rgb(222, 146, 0)
COL_BODY_HI = rgb(255, 244, 152)
COL_BODY_RIM = rgb(255, 232, 110)
COL_BODY_OUTLINE = rgb(168, 102, 0)

COL_BELLY_BASE = rgb(255, 241, 184)
COL_BELLY_SHADOW = rgb(238, 202, 122)

COL_SCLERA = rgb(220, 224, 132)
COL_SCLERA_SH = rgb(172, 180, 92)
COL_PUPIL = rgb(30, 30, 26)

COL_PACK_BASE = rgb(124, 112, 102)
COL_PACK_SH = rgb(78, 69, 62)
COL_PACK_HI = rgb(168, 156, 144)

COL_BOOK_COVER = rgb(168, 158, 144)
COL_BOOK_SH = rgb(116, 108, 96)
COL_BOOK_PAGES = rgb(238, 230, 214)

COL_TOAST_CRUST = rgb(198, 114, 34)
COL_TOAST_CRUST_SH = rgb(138, 70, 14)
COL_TOAST_CRUMB = rgb(250, 224, 166)
COL_TOAST_CRUMB_SH = rgb(228, 174, 96)

COL_LIQUID_MAIN = rgb(158, 48, 242)
COL_LIQUID_DEEP = rgb(104, 22, 188)
COL_LIQUID_GLOW = rgb(216, 126, 255)


def draw_milk_frog(params: dict) -> Image.Image:
    """
    Render a single 192x208 Milk Frog frame from rig parameters.
    All coordinates are in SS=2 space (384x416).
    """
    canvas = np.zeros((H, W, 4), dtype=np.float32)

    # Extract animation parameters with defaults
    cx = W * 0.50 + params.get("dx", 0.0) * SS
    cy = H * 0.56 + params.get("dy", 0.0) * SS
    squash_x = params.get("sx", 1.0)
    squash_y = params.get("sy", 1.0)
    tilt = math.radians(params.get("tilt", 0.0))  # body lean degrees
    facing = params.get("facing", 1.0)  # +1 normal/rightish, -1 leftish, 0 front

    # Limbs
    l_leg_ang = math.radians(params.get("l_leg", 0.0))
    r_leg_ang = math.radians(params.get("r_leg", 0.0))
    l_leg_lift = params.get("l_lift", 0.0) * SS
    r_leg_lift = params.get("r_lift", 0.0) * SS

    l_arm_ang = math.radians(params.get("l_arm", 18.0))   # viewer-left (book arm)
    r_arm_ang = math.radians(params.get("r_arm", -18.0))  # viewer-right (flask arm)
    l_arm_lift = params.get("l_arm_lift", 0.0) * SS
    r_arm_lift = params.get("r_arm_lift", 0.0) * SS

    # Props
    flask_tilt = math.radians(params.get("flask_tilt", 0.0))
    liquid_tilt = math.radians(params.get("liquid_tilt", 0.0))
    toast_tilt = math.radians(params.get("toast_tilt", -4.0))
    toast_drop = params.get("toast_drop", 0.0) * SS
    pack_bob = params.get("pack_bob", 0.0) * SS

    # Face / eyes
    blink = params.get("blink", 0.0)  # 0 open, 1 closed
    eye_mode = params.get("eye_mode", "normal")  # normal, happy, dizzy, focus, review
    look_x = params.get("look_x", 0.0)  # -1..1
    look_y = params.get("look_y", 0.0)  # -1..1

    # Effects
    sparkles = params.get("sparkles", [])  # list of (x_off, y_off, size, color_rgb)
    bubbles = params.get("bubbles", [])    # list of (x_off, y_off, radius, alpha)
    sweat = params.get("sweat", 0.0)
    wave_lines = params.get("wave_lines", 0.0)
    shadow_scale = params.get("shadow_scale", 1.0)
    flip_h = params.get("flip_h", False)

    # 1. Ground contact shadow
    draw_soft_ellipse_shadow(
        canvas,
        cx,
        H * 0.895,
        52.0 * SS * shadow_scale,
        11.0 * SS * shadow_scale,
        alpha_max=0.22 * shadow_scale,
    )

    # Helper: transform point from local body space to canvas space
    def local_to_world(lx, ly):
        lx_s = lx * squash_x
        ly_s = ly * squash_y
        ca = math.cos(tilt)
        sa = math.sin(tilt)
        wx = cx + lx_s * ca - ly_s * sa
        wy = cy + lx_s * sa + ly_s * ca
        return wx, wy

    # Local body-space coordinates for every pixel
    rx_b, ry_b = rot_coords(XX, YY, cx, cy, tilt)
    rx_b = rx_b / squash_x
    ry_b = ry_b / squash_y

    # 2. Backpack (behind body, peeking on left/back side)
    pack_x = -40.0 * SS if facing >= 0 else 40.0 * SS
    pack_y = -6.0 * SS + pack_bob
    px, py = rot_coords(rx_b, ry_b, pack_x, pack_y, math.radians(-10 if facing >= 0 else 10))
    sdf_p, npx, npy = sdf_round_box(px, py, 18.0 * SS, 28.0 * SS, 10.0 * SS)
    draw_shaded_sdf(canvas, sdf_p, npx, npy, COL_PACK_BASE, COL_PACK_SH, COL_PACK_HI, spec_strength=0.06)
    # Backpack pocket detail
    sdf_pk, npkx, npky = sdf_round_box(px + (3.0 * SS if facing >= 0 else -3.0 * SS), py + 8.0 * SS, 11.0 * SS, 11.0 * SS, 5.0 * SS)
    draw_shaded_sdf(canvas, sdf_pk, npkx, npky, COL_PACK_SH * 1.15, COL_PACK_SH * 0.85, COL_PACK_BASE, spec_strength=0.04)

    # 3. Back/both legs (drawn slightly behind lower body)
    def draw_leg(side: int, ang: float, lift: float):
        # side: -1 left, +1 right
        hip_x = side * 19.0 * SS
        hip_y = 44.0 * SS - lift
        foot_x = hip_x + math.sin(ang) * 20.0 * SS
        foot_y = hip_y + math.cos(ang) * 21.0 * SS
        wx1, wy1 = local_to_world(hip_x, hip_y)
        wx2, wy2 = local_to_world(foot_x, foot_y)
        sdf_l, nlx, nly = sdf_capsule(XX, YY, wx1, wy1, wx2, wy2, 11.5 * SS)
        draw_shaded_sdf(
            canvas, sdf_l, nlx, nly,
            COL_BODY_BASE, COL_BODY_SHADOW, COL_BODY_HI,
            spec_strength=0.10, outline_col=COL_BODY_OUTLINE, outline_w=1.2
        )
        # 3 adorable rounded toes at the foot
        toe_dir = 1.0 if facing >= 0 else -1.0
        for ti, (tx_o, ty_o) in enumerate([(-4.5, 4.0), (1.5, 5.5), (7.0, 3.0)]):
            twx = wx2 + tx_o * toe_dir * SS
            twy = wy2 + ty_o * SS
            sdf_t, ntx, nty = sdf_ellipse(XX - twx, YY - twy, 5.2 * SS, 4.6 * SS)
            draw_shaded_sdf(
                canvas, sdf_t, ntx, nty,
                COL_BODY_BASE * 0.96, COL_BODY_SHADOW, COL_BODY_HI,
                spec_strength=0.08
            )

    draw_leg(-1, l_leg_ang, l_leg_lift)
    draw_leg(+1, r_leg_ang, r_leg_lift)

    # 4. Main rounded-dome plump body (faithful Milk Frog silhouette: smooth round dome top, chubby bottom)
    # Map ry_b in [-62*SS, +54*SS]
    body_h = 58.0 * SS
    y_norm = (ry_b + 4.0 * SS) / body_h  # -1 at top, +1 at bottom
    # Smooth egg/thumb-like width profile: nicely rounded dome at top (~34*SS), chubby bottom (~49*SS)
    t_pear = smoothstep(-0.85, 0.65, y_norm)
    half_w = (33.5 + 15.5 * t_pear) * SS
    # Soft chubbiness at lower belly
    half_w = half_w + 3.0 * SS * np.exp(-((y_norm - 0.30) ** 2) / 0.25)

    # Superellipse-like top rounding so head crown is plump & smooth (not pointy)
    nx_body = rx_b / (half_w + 1e-6)
    ny_body = y_norm
    p_exp = np.where(ny_body < 0.0, 2.25, 2.05)
    d_body = (np.abs(nx_body) ** p_exp + np.abs(ny_body) ** p_exp + 1e-8) ** (1.0 / p_exp)
    sdf_body = (d_body - 1.0) * 44.0 * SS

    draw_shaded_sdf(
        canvas, sdf_body, np.clip(nx_body, -0.98, 0.98), np.clip(ny_body, -0.98, 0.98),
        COL_BODY_BASE, COL_BODY_SHADOW, COL_BODY_HI,
        rim_col=COL_BODY_RIM, spec_strength=0.14, spec_power=16.0,
        outline_col=COL_BODY_OUTLINE, outline_w=1.4
    )

    # 5. Soft cream-yellow oval belly patch (clipped inside body)
    belly_cx = 2.0 * SS * (1.0 if facing >= 0 else -1.0)
    belly_cy = 18.0 * SS
    sdf_bel, nbx, nby = sdf_ellipse(rx_b - belly_cx, ry_b - belly_cy, 33.5 * SS, 29.0 * SS)
    # Soft feather on belly edge, clipped to body
    body_mask = 1.0 - smoothstep(-1.5, 0.5, sdf_body)
    belly_alpha = (1.0 - smoothstep(-5.0 * SS, 2.5 * SS, sdf_bel)) * body_mask * 0.90
    if np.max(belly_alpha) > 1e-4:
        r2 = np.clip(nbx * nbx + nby * nby, 0.0, 0.98)
        nz = np.sqrt(1.0 - r2)
        wrap = np.clip((nbx * -0.35 + nby * -0.45 + nz * 0.8 + 0.4) / 1.4, 0.0, 1.0)
        bcol = COL_BELLY_SHADOW[None, None, :] * (1.0 - wrap[..., None]) + COL_BELLY_BASE[None, None, :] * wrap[..., None]
        src = np.zeros_like(canvas)
        src[..., :3] = np.clip(bcol, 0.0, 1.0)
        src[..., 3] = belly_alpha
        composite_over(canvas, src)

    # 6. Backpack straps over shoulders (curved capsules hugging shoulders below eyes)
    for side in (-1, 1):
        sx1, sy1 = side * 31.0 * SS, -12.0 * SS
        sx2, sy2 = side * 41.5 * SS, 13.0 * SS
        smx, smy = side * 38.5 * SS, -1.0 * SS
        sdf_s1, ns1x, ns1y = sdf_capsule(rx_b, ry_b, sx1, sy1, smx, smy, 5.2 * SS)
        sdf_s2, ns2x, ns2y = sdf_capsule(rx_b, ry_b, smx, smy, sx2, sy2, 5.2 * SS)
        sdf_s = np.minimum(sdf_s1, sdf_s2)
        # Keep strap neatly hugged to body
        strap_clip = 1.0 - smoothstep(-1.0, 4.0 * SS, sdf_body)
        if np.max(1.0 - smoothstep(-1.0, 1.0, sdf_s)) > 1e-4:
            # Draw with strap shading
            alpha_s = (1.0 - smoothstep(-0.9, 0.9, sdf_s)) * strap_clip
            src = np.zeros_like(canvas)
            shade = np.clip(0.65 - (ry_b + 10.0 * SS) / (55.0 * SS) * 0.25, 0.35, 1.0)
            src[..., :3] = COL_PACK_SH[None, None, :] * (1.0 - shade[..., None]) + COL_PACK_BASE[None, None, :] * shade[..., None]
            src[..., 3] = alpha_s
            composite_over(canvas, src)

    # 7. Eyes (wide-set frog eyes with pale olive-yellow sclera & dark pupils)
    eye_y = -34.5 * SS + look_y * 2.2 * SS
    eye_l_x = -14.5 * SS + look_x * 3.0 * SS
    eye_r_x = 16.5 * SS + look_x * 3.0 * SS
    eye_r = 9.2 * SS

    for ex in (eye_l_x, eye_r_x):
        # Soft eye socket shadow
        dx_e = rx_b - ex
        dy_e = ry_b - eye_y
        # Sclera ring
        sdf_sc, nscx, nscy = sdf_ellipse(dx_e, dy_e, eye_r, eye_r * 1.05)
        draw_shaded_sdf(canvas, sdf_sc, nscx, nscy, COL_SCLERA, COL_SCLERA_SH, rgb(246, 248, 195), spec_strength=0.10)

        if eye_mode == "happy":
            # Cute happy upward smiling crescent ^ (parabola arc)
            y_curve = 0.14 * (dx_e * dx_e) / SS - 2.2 * SS
            arc_d = np.abs(dy_e - y_curve) - 1.7 * SS
            arc_mask = (1.0 - smoothstep(-0.8, 0.8, arc_d)) * (np.abs(dx_e) < 5.6 * SS)
            src = np.zeros_like(canvas)
            src[..., :3] = COL_PUPIL
            src[..., 3] = arc_mask
            composite_over(canvas, src)
        elif eye_mode == "dizzy":
            # Cute X / spiral dizzy eyes
            d1 = np.abs(dx_e - dy_e) / 1.414 - 1.5 * SS
            d2 = np.abs(dx_e + dy_e) / 1.414 - 1.5 * SS
            box = np.maximum(np.abs(dx_e), np.abs(dy_e)) - 4.8 * SS
            x_sdf = np.maximum(np.minimum(d1, d2), box)
            src = np.zeros_like(canvas)
            src[..., :3] = COL_PUPIL
            src[..., 3] = 1.0 - smoothstep(-0.8, 0.8, x_sdf)
            composite_over(canvas, src)
        else:
            # Pupil tracking look_x, look_y
            px_o = ex + look_x * 3.4 * SS
            py_o = eye_y + look_y * 3.2 * SS
            p_rad = 5.3 * SS
            sdf_pu, npux, npuy = sdf_ellipse(rx_b - px_o, ry_b - py_o, p_rad, p_rad * 1.06)
            draw_shaded_sdf(canvas, sdf_pu, npux, npuy, COL_PUPIL, rgb(12, 12, 10), rgb(90, 90, 82), spec_strength=0.05)

            # White specular catchlight
            sdf_gl, _, _ = sdf_ellipse(rx_b - (px_o - 1.8 * SS), ry_b - (py_o - 2.0 * SS), 1.9 * SS, 1.9 * SS)
            gl_a = 1.0 - smoothstep(-0.6, 0.6, sdf_gl)
            src = np.zeros_like(canvas)
            src[..., :3] = 1.0
            src[..., 3] = gl_a * 0.92
            composite_over(canvas, src)

            # Eyelid for blink / focus / review
            lid_drop = blink
            if eye_mode == "focus":
                lid_drop = max(lid_drop, 0.28)
            elif eye_mode == "review":
                lid_drop = max(lid_drop, 0.34)
            if lid_drop > 0.02:
                lid_y = eye_y - eye_r * 1.1 + lid_drop * (eye_r * 2.15)
                lid_mask = (1.0 - smoothstep(-0.8, 0.8, ry_b - lid_y)) * (1.0 - smoothstep(-0.8, 0.8, sdf_sc - 0.8))
                src = np.zeros_like(canvas)
                src[..., :3] = COL_BODY_BASE
                src[..., 3] = lid_mask
                composite_over(canvas, src)
                # Thin eyelid crease line
                crease = 1.0 - smoothstep(0.0, 1.5 * SS, np.abs(ry_b - lid_y))
                src2 = np.zeros_like(canvas)
                src2[..., :3] = COL_BODY_OUTLINE
                src2[..., 3] = crease * (1.0 - smoothstep(-0.8, 0.8, sdf_sc)) * 0.65
                composite_over(canvas, src2)

    # 8. Mouth slit + Iconic Toasted Bread Slice (吐司)
    mouth_y = -18.5 * SS + look_y * 1.2 * SS
    mouth_x = 1.5 * SS + look_x * 2.0 * SS
    # Dark flat slit mouth
    sdf_m, _, _ = sdf_capsule(rx_b, ry_b, mouth_x - 14.0 * SS, mouth_y, mouth_x + 14.0 * SS, mouth_y - 1.2 * SS, 1.6 * SS)
    src = np.zeros_like(canvas)
    src[..., :3] = rgb(48, 30, 12)
    src[..., 3] = 1.0 - smoothstep(-0.7, 0.7, sdf_m)
    composite_over(canvas, src)

    # Soft shadow cast by toast onto belly
    t_cx = mouth_x + 3.0 * SS
    t_cy = mouth_y + 15.5 * SS + toast_drop
    t_wx, t_wy = local_to_world(t_cx, t_cy)
    draw_soft_ellipse_shadow(canvas, t_wx + 2.0 * SS, t_wy + 6.0 * SS, 19.0 * SS, 14.0 * SS, alpha_max=0.20, col=(0.55, 0.32, 0.02))

    # Toast slice (classic bread shape: rounded square + slightly wider domed crown)
    tx, ty = rot_coords(rx_b, ry_b, t_cx, t_cy, toast_tilt)
    sdf_t_base, ntx, nty = sdf_round_box(tx, ty + 2.5 * SS, 15.5 * SS, 13.0 * SS, 4.2 * SS)
    sdf_t_top, _, _ = sdf_round_box(tx, ty - 7.5 * SS, 16.8 * SS, 6.2 * SS, 5.2 * SS)
    sdf_toast = np.minimum(sdf_t_base, sdf_t_top)
    draw_shaded_sdf(
        canvas, sdf_toast, ntx, nty,
        COL_TOAST_CRUST, COL_TOAST_CRUST_SH, rgb(232, 162, 82),
        spec_strength=0.06
    )
    # Inner lighter toasted crumb
    sdf_crumb = sdf_toast + 3.0 * SS
    draw_shaded_sdf(
        canvas, sdf_crumb, ntx * 0.7, nty * 0.7,
        COL_TOAST_CRUMB, COL_TOAST_CRUMB_SH, rgb(255, 245, 214),
        spec_strength=0.04
    )

    # 9. Left Arm (viewer-left) + Hardcover Book
    sh_lx, sh_ly = -30.0 * SS, -4.0 * SS - l_arm_lift
    hand_lx = sh_lx - math.sin(l_arm_ang) * 16.0 * SS - 9.0 * SS
    hand_ly = sh_ly + math.cos(l_arm_ang) * 22.0 * SS
    w_shlx, w_shly = local_to_world(sh_lx, sh_ly)
    w_hlx, w_hly = local_to_world(hand_lx, hand_ly)

    # Arm capsule
    sdf_la, nlax, nlay = sdf_capsule(XX, YY, w_shlx, w_shly, w_hlx, w_hly, 9.2 * SS)
    draw_shaded_sdf(
        canvas, sdf_la, nlax, nlay,
        COL_BODY_BASE, COL_BODY_SHADOW, COL_BODY_HI,
        spec_strength=0.10, outline_col=COL_BODY_OUTLINE, outline_w=1.1
    )

    # Book tucked under/held by left arm
    book_wx = w_hlx + 6.5 * SS
    book_wy = w_hly - 3.5 * SS
    book_ang = tilt + math.radians(-14.0) + (l_arm_ang - math.radians(18.0)) * 0.45
    bx, by = rot_coords(XX, YY, book_wx, book_wy, book_ang)
    # Book cover
    sdf_bk, nbkx, nbky = sdf_round_box(bx, by, 7.2 * SS, 18.5 * SS, 2.2 * SS)
    draw_shaded_sdf(canvas, sdf_bk, nbkx, nbky, COL_BOOK_COVER, COL_BOOK_SH, rgb(210, 202, 190), spec_strength=0.05)
    # Book pages edge (lighter strip on front-left edge)
    sdf_pg, npgx, npgy = sdf_round_box(bx - 3.2 * SS, by, 2.8 * SS, 17.0 * SS, 1.0 * SS)
    draw_shaded_sdf(canvas, sdf_pg, npgx, npgy, COL_BOOK_PAGES, rgb(206, 196, 180), rgb(252, 248, 238), spec_strength=0.03)

    # Little yellow hand fingers wrapping around the book
    for fy in (-4.0, 0.5, 5.0):
        sdf_f, nfx, nfy = sdf_ellipse(XX - (w_hlx + 1.0 * SS), YY - (w_hly + fy * SS), 4.6 * SS, 3.0 * SS)
        draw_shaded_sdf(canvas, sdf_f, nfx, nfy, COL_BODY_BASE, COL_BODY_SHADOW, COL_BODY_HI, spec_strength=0.08)

    # 10. Right Arm (viewer-right) + Glowing Purple Erlenmeyer Flask (锥形瓶)
    sh_rx, sh_ry = 31.0 * SS, -4.0 * SS - r_arm_lift
    hand_rx = sh_rx + math.sin(-r_arm_ang) * 17.0 * SS + 14.0 * SS
    hand_ry = sh_ry + math.cos(-r_arm_ang) * 13.0 * SS - 3.0 * SS
    w_shrx, w_shry = local_to_world(sh_rx, sh_ry)
    w_hrx, w_hry = local_to_world(hand_rx, hand_ry)

    sdf_ra, nrax, nray = sdf_capsule(XX, YY, w_shrx, w_shry, w_hrx, w_hry, 8.8 * SS)
    draw_shaded_sdf(
        canvas, sdf_ra, nrax, nray,
        COL_BODY_BASE, COL_BODY_SHADOW, COL_BODY_HI,
        spec_strength=0.10, outline_col=COL_BODY_OUTLINE, outline_w=1.1
    )

    # Erlenmeyer Flask held in right hand
    flask_wx = w_hrx + 1.0 * SS
    flask_wy = w_hry + 11.0 * SS
    f_ang = tilt * 0.4 + flask_tilt
    fx, fy = rot_coords(XX, YY, flask_wx, flask_wy, f_ang)

    # Flask geometry:
    # Neck: fy in [-18*SS, -5*SS], half_w = 4.2*SS
    # Cone: fy in [-5*SS, +16*SS], half_w widens linearly from 4.2*SS to 14.5*SS
    # Rounded bottom around fy = +16*SS
    neck_sdf, _, _ = sdf_round_box(fx, fy + 11.5 * SS, 4.3 * SS, 7.5 * SS, 1.5 * SS)
    # Conical trapezoid SDF approximation
    t_cone = np.clip((fy + 5.0 * SS) / (21.0 * SS), 0.0, 1.0)
    cone_hw = (4.3 + 10.6 * t_cone) * SS
    # Slightly rounded base
    cone_dx = np.abs(fx) - cone_hw
    cone_dy = np.maximum(-5.5 * SS - fy, fy - 16.5 * SS)
    cone_sdf = np.maximum(cone_dx, cone_dy)
    # Round corners of cone bottom
    bot_r = 4.0 * SS
    in_bot = (fy > 12.5 * SS)
    # smooth bottom curve
    cone_sdf = np.where(
        in_bot,
        np.sqrt(np.maximum(np.abs(fx) - (14.9 * SS - bot_r), 0.0) ** 2 + np.maximum(fy - (16.5 * SS - bot_r), 0.0) ** 2 + 1e-8) - bot_r,
        cone_sdf,
    )
    flask_sdf = np.minimum(neck_sdf, cone_sdf)

    # Translucent glass body fill
    glass_a = (1.0 - smoothstep(-0.9, 0.9, flask_sdf))
    if np.max(glass_a) > 1e-4:
        # Subtle bluish-white glass tint
        src_g = np.zeros_like(canvas)
        src_g[..., 0] = 0.88
        src_g[..., 1] = 0.92
        src_g[..., 2] = 0.98
        src_g[..., 3] = glass_a * 0.28
        composite_over(canvas, src_g)

        # Glowing Purple Liquid inside lower half of flask (with slosh tilt!)
        inner_mask = 1.0 - smoothstep(-2.4 * SS, -1.0 * SS, flask_sdf)
        # Sloshing surface plane in flask coords
        surf_y = 3.5 * SS + fx * math.tan(liquid_tilt)
        liq_mask = inner_mask * (1.0 - smoothstep(-1.0, 1.0, surf_y - fy))
        if np.max(liq_mask) > 1e-4:
            # Rich glowing violet gradient
            depth = np.clip((fy - surf_y) / (14.0 * SS), 0.0, 1.0)
            lcol = COL_LIQUID_GLOW[None, None, :] * (1.0 - depth[..., None]) * 0.55 + COL_LIQUID_MAIN[None, None, :] * 0.65
            # Deepen edges
            edge_d = np.clip(np.abs(fx) / (cone_hw + 1e-6), 0.0, 1.0)
            lcol = lcol * (1.0 - edge_d[..., None] * 0.35) + COL_LIQUID_DEEP[None, None, :] * (edge_d[..., None] * 0.35)
            # Bright caustic glow near bottom center
            caustic = np.exp(-((fx / (7.0 * SS)) ** 2 + ((fy - 11.0 * SS) / (5.0 * SS)) ** 2)) * 0.45
            lcol = lcol + COL_LIQUID_GLOW[None, None, :] * caustic[..., None]
            # Meniscus highlight along surface
            meniscus = np.exp(-((fy - surf_y) / (1.5 * SS)) ** 2) * inner_mask * 0.65
            lcol = lcol + rgb(245, 200, 255)[None, None, :] * meniscus[..., None]

            src_l = np.zeros_like(canvas)
            src_l[..., :3] = np.clip(lcol, 0.0, 1.0)
            src_l[..., 3] = liq_mask * 0.92
            composite_over(canvas, src_l)

        # Glass outline & glossy left specular streak
        rim_mask = (1.0 - smoothstep(0.0, 1.8 * SS, np.abs(flask_sdf)))
        src_r = np.zeros_like(canvas)
        src_r[..., 0] = 0.78
        src_r[..., 1] = 0.80
        src_r[..., 2] = 0.88
        src_r[..., 3] = rim_mask * 0.75
        composite_over(canvas, src_r)

        # Top glass lip ellipse
        lip_sdf, _, _ = sdf_ellipse(fx, fy + 18.0 * SS, 5.4 * SS, 1.6 * SS)
        lip_a = 1.0 - smoothstep(-0.8, 0.8, lip_sdf)
        src_lip = np.zeros_like(canvas)
        src_lip[..., :3] = rgb(230, 236, 248)
        src_lip[..., 3] = lip_a * 0.82
        composite_over(canvas, src_lip)

        # Glossy white highlight streak along left cone wall
        hi_d = np.abs(fx + cone_hw * 0.52) - 1.4 * SS
        hi_y = (fy > -4.0 * SS) & (fy < 12.0 * SS)
        hi_a = (1.0 - smoothstep(-0.8, 0.8, hi_d)) * hi_y * glass_a * 0.65
        src_hi = np.zeros_like(canvas)
        src_hi[..., :3] = 1.0
        src_hi[..., 3] = hi_a
        composite_over(canvas, src_hi)

        # Tiny white graduation tick marks on flask
        for ty_tick in (1.0, 5.5, 10.0):
            tick_sdf, _, _ = sdf_round_box(fx - 1.5 * SS, fy - ty_tick * SS, 2.8 * SS, 0.55 * SS, 0.2 * SS)
            ta = (1.0 - smoothstep(-0.5, 0.5, tick_sdf)) * glass_a * 0.78
            src_tk = np.zeros_like(canvas)
            src_tk[..., :3] = 1.0
            src_tk[..., 3] = ta
            composite_over(canvas, src_tk)

    # Right hand fingers gripping the flask neck
    for fy_f in (-3.0, 0.5, 4.0):
        sdf_rf, nrfx, nrfy = sdf_ellipse(XX - (w_hrx + 5.5 * SS), YY - (w_hry + fy_f * SS), 4.0 * SS, 2.6 * SS)
        draw_shaded_sdf(canvas, sdf_rf, nrfx, nrfy, COL_BODY_BASE, COL_BODY_SHADOW, COL_BODY_HI, spec_strength=0.08)

    # 11. Optional cute effects (bubbles / sparkles / sweat / wave lines)
    for bx_o, by_o, br, ba in bubbles:
        bwx = flask_wx + bx_o * SS
        bwy = flask_wy + by_o * SS
        sdf_b, nbx, nby = sdf_ellipse(XX - bwx, YY - bwy, br * SS, br * SS)
        b_alpha = (1.0 - smoothstep(-0.8, 0.8, sdf_b)) * ba
        src_b = np.zeros_like(canvas)
        src_b[..., :3] = COL_LIQUID_GLOW
        src_b[..., 3] = b_alpha
        composite_over(canvas, src_b)

    for sx_o, sy_o, sz, scol in sparkles:
        swx = cx + sx_o * SS
        swy = cy + sy_o * SS
        dx_s = np.abs(XX - swx)
        dy_s = np.abs(YY - swy)
        # 4-point star sparkle
        star = (dx_s / (sz * SS) + dy_s / (sz * SS * 0.28))
        star2 = (dy_s / (sz * SS) + dx_s / (sz * SS * 0.28))
        sp_d = np.minimum(star, star2) - 1.0
        sp_a = 1.0 - smoothstep(-0.25, 0.25, sp_d)
        src_sp = np.zeros_like(canvas)
        src_sp[..., :3] = scol
        src_sp[..., 3] = sp_a * 0.95
        composite_over(canvas, src_sp)

    if sweat > 0.05:
        swx, swy = local_to_world(-28.0 * SS, -44.0 * SS + (1.0 - sweat) * 6.0 * SS)
        sdf_sw, nswx, nswy = sdf_ellipse(XX - swx, YY - swy, 3.6 * SS, 5.4 * SS)
        draw_shaded_sdf(canvas, sdf_sw, nswx, nswy, rgb(110, 210, 255), rgb(50, 150, 230), rgb(225, 248, 255), spec_strength=0.25)

    if wave_lines > 0.05:
        # Little cheerful motion arcs near waving hand
        for k_arc in (0, 1):
            arc_r = (14.0 + k_arc * 6.5) * SS
            dx_w = XX - (w_hrx + 10.0 * SS)
            dy_w = YY - (w_hry - 14.0 * SS)
            dist = np.sqrt(dx_w * dx_w + dy_w * dy_w + 1e-6)
            ang = np.arctan2(dy_w, dx_w)
            in_ang = (ang > -1.35) & (ang < -0.15)
            arc_a = (1.0 - smoothstep(0.0, 1.8 * SS, np.abs(dist - arc_r))) * in_ang * wave_lines * 0.85
            src_w = np.zeros_like(canvas)
            src_w[..., :3] = rgb(255, 196, 40)
            src_w[..., 3] = arc_a
            composite_over(canvas, src_w)

    # Convert to uint8 RGBA & Lanczos downsample to 192x208
    img_u8 = np.clip(canvas * 255.0 + 0.5, 0, 255).astype(np.uint8)
    img = Image.fromarray(img_u8, mode="RGBA")
    if flip_h:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.resize((CELL_W, CELL_H), Image.Resampling.LANCZOS)
    return img


# ---------------------------------------------------------------------------
# Animation Row Definitions (Codex Pets v2: 11 rows x 8 cols)
# ---------------------------------------------------------------------------

def build_all_rows():
    """Return list of 11 rows, each a list of 8 (params_dict or None)."""
    rows = []

    # Row 0: idle (6 frames, cols 0-5)
    r0 = []
    for i in range(6):
        t = i / 6.0 * 2.0 * math.pi
        breathe = math.sin(t)
        r0.append({
            "dy": -1.5 * breathe,
            "sx": 1.0 - 0.025 * breathe,
            "sy": 1.0 + 0.03 * breathe,
            "toast_tilt": -4.0 + 2.5 * math.sin(t + 0.6),
            "liquid_tilt": 4.0 * math.sin(t),
            "blink": 1.0 if i == 4 else (0.35 if i == 3 else 0.0),
            "l_arm": 18.0 + 3.0 * breathe,
            "r_arm": -18.0 - 3.0 * breathe,
            "pack_bob": -1.0 * breathe,
        })
    rows.append(r0 + [None, None])

    # Row 1: running-right (8 frames, cols 0-7)
    r1 = []
    for i in range(8):
        t = i / 8.0 * 2.0 * math.pi
        stride = math.sin(t)
        bounce = abs(math.cos(t))
        r1.append({
            "dx": 2.0 * math.sin(t),
            "dy": -7.5 * bounce + 2.0,
            "sx": 1.0 + 0.04 * (1.0 - bounce),
            "sy": 1.0 - 0.04 * (1.0 - bounce),
            "tilt": 9.5 + 2.5 * math.sin(t),
            "l_leg": 34.0 * stride,
            "r_leg": -34.0 * stride,
            "l_lift": max(0.0, -stride) * 7.0,
            "r_lift": max(0.0, stride) * 7.0,
            "l_arm": 20.0 - 20.0 * stride,
            "r_arm": -22.0 + 20.0 * stride,
            "flask_tilt": -10.0 + 12.0 * stride,
            "liquid_tilt": 18.0 * math.cos(t),
            "toast_tilt": -6.0 + 7.0 * math.sin(t + 0.5),
            "pack_bob": -3.5 * bounce,
            "look_x": 0.45,
            "shadow_scale": 0.85 + 0.15 * (1.0 - bounce),
        })
    rows.append(r1)

    # Row 2: running-left (8 frames, cols 0-7) - cleanly mirrored running-right
    r2 = [dict(p, flip_h=True) for p in r1]
    rows.append(r2)

    # Row 3: waving (4 frames, cols 0-3)
    r3 = []
    for i in range(4):
        t = i / 4.0 * 2.0 * math.pi
        w = math.sin(t)
        r3.append({
            "dy": -3.0 * abs(w),
            "sx": 1.0 - 0.02 * abs(w),
            "sy": 1.0 + 0.03 * abs(w),
            "tilt": -4.0 + 3.0 * w,
            "r_arm": -115.0 + 22.0 * w,
            "r_arm_lift": 12.0,
            "flask_tilt": -16.0 + 18.0 * w,
            "liquid_tilt": -22.0 * w,
            "eye_mode": "happy",
            "toast_tilt": -2.0 + 4.0 * w,
            "wave_lines": 0.9 if i in (1, 3) else 0.45,
        })
    rows.append(r3 + [None, None, None, None])

    # Row 4: jumping (5 frames, cols 0-4)
    # 0: squash anticipation, 1: launch up, 2: peak air, 3: descend, 4: landing squash
    r4_specs = [
        {"dy": 7.0, "sx": 1.12, "sy": 0.88, "l_arm": 32.0, "r_arm": -32.0, "toast_tilt": -10.0, "shadow_scale": 1.12},
        {"dy": -12.0, "sx": 0.92, "sy": 1.10, "l_leg": -18.0, "r_leg": 18.0, "l_lift": 5.0, "r_lift": 5.0,
         "l_arm": -25.0, "r_arm": -85.0, "r_arm_lift": 8.0, "flask_tilt": -12.0, "liquid_tilt": -16.0, "shadow_scale": 0.78},
        {"dy": -22.0, "sx": 0.96, "sy": 1.06, "l_leg": -28.0, "r_leg": 28.0, "l_lift": 9.0, "r_lift": 9.0,
         "l_arm": -40.0, "r_arm": -105.0, "r_arm_lift": 12.0, "flask_tilt": -18.0, "liquid_tilt": 10.0, "eye_mode": "happy",
         "sparkles": [(-38, -56, 8, rgb(255, 224, 60)), (44, -52, 7, rgb(210, 120, 255))], "shadow_scale": 0.62},
        {"dy": -9.0, "sx": 0.95, "sy": 1.05, "l_leg": -10.0, "r_leg": 10.0, "l_lift": 3.0, "r_lift": 3.0,
         "l_arm": -10.0, "r_arm": -55.0, "flask_tilt": 8.0, "liquid_tilt": 18.0, "shadow_scale": 0.82},
        {"dy": 5.5, "sx": 1.10, "sy": 0.90, "l_arm": 28.0, "r_arm": -28.0, "toast_tilt": -8.0, "liquid_tilt": -10.0, "shadow_scale": 1.10},
    ]
    rows.append(r4_specs + [None, None, None])

    # Row 5: failed / error (8 frames, cols 0-7)
    # Cute panic: dizzy X eyes, trembling, sweat drop, purple flask fizzing bubbles!
    r5 = []
    for i in range(8):
        t = i / 8.0 * 2.0 * math.pi
        shiver = 3.2 * math.sin(t * 2.0)
        r5.append({
            "dx": shiver,
            "dy": 4.0 + 1.5 * math.sin(t),
            "sx": 1.06,
            "sy": 0.94,
            "tilt": -6.0 + 4.0 * math.sin(t * 2.0),
            "eye_mode": "dizzy",
            "toast_tilt": 10.0 + 6.0 * math.sin(t),
            "toast_drop": 2.5,
            "l_arm": 35.0 + 8.0 * math.sin(t),
            "r_arm": -42.0 + 10.0 * math.cos(t),
            "flask_tilt": 16.0 * math.sin(t),
            "liquid_tilt": -22.0 * math.sin(t),
            "sweat": 0.5 + 0.5 * math.sin(t),
            "bubbles": [
                (2.0 * math.sin(t), -24.0 - (i % 4) * 5.5, 3.8, 0.85),
                (-5.0, -32.0 - ((i + 2) % 4) * 5.0, 2.8, 0.65),
                (6.0, -28.0 - ((i + 1) % 4) * 4.5, 2.4, 0.55),
            ],
        })
    rows.append(r5)

    # Row 6: waiting for input (6 frames, cols 0-5)
    # Attentively waiting, gentle sway, looking up curiously, foot tapping
    r6 = []
    for i in range(6):
        t = i / 6.0 * 2.0 * math.pi
        sway = math.sin(t)
        r6.append({
            "dy": -1.5 * abs(sway),
            "tilt": 4.5 * sway,
            "look_x": 0.35 * sway,
            "look_y": -0.55,
            "blink": 1.0 if i == 5 else 0.0,
            "r_lift": 4.0 if i in (1, 2) else 0.0,
            "r_leg": -10.0 if i in (1, 2) else 0.0,
            "toast_tilt": -3.0 + 3.0 * sway,
            "liquid_tilt": 6.0 * sway,
        })
    rows.append(r6 + [None, None])

    # Row 7: running / active task (6 frames, cols 0-5)
    # Energetic lab/coding hustle: swirling purple flask with glowing sparkles & rising bubbles!
    r7 = []
    for i in range(6):
        t = i / 6.0 * 2.0 * math.pi
        s = math.sin(t)
        c = math.cos(t)
        r7.append({
            "dy": -3.5 * abs(s),
            "sx": 1.0 - 0.03 * abs(s),
            "sy": 1.0 + 0.03 * abs(s),
            "tilt": 5.0 + 3.0 * s,
            "eye_mode": "focus",
            "look_x": 0.35,
            "look_y": -0.1,
            "r_arm": -55.0 + 18.0 * s,
            "r_arm_lift": 7.0 + 4.0 * c,
            "l_arm": 10.0 - 8.0 * s,
            "flask_tilt": 16.0 * c,
            "liquid_tilt": -24.0 * s,
            "toast_tilt": -5.0 + 4.0 * c,
            "bubbles": [
                (0.0 + 3.0 * s, -22.0 - (i % 3) * 6.5, 3.2, 0.85),
                (-4.0 * c, -28.0 - ((i + 1) % 3) * 5.5, 2.3, 0.70),
            ],
            "sparkles": [
                (52.0, -34.0 + 4.0 * s, 6.5 if i % 2 == 0 else 4.5, rgb(218, 128, 255)),
                (36.0, -52.0 - 3.0 * c, 5.0 if i % 2 == 1 else 3.5, rgb(255, 226, 80)),
            ],
        })
    rows.append(r7 + [None, None])

    # Row 8: review / task ready (6 frames, cols 0-5)
    # Satisfied inspecting & nodding with a golden sparkle!
    r8 = []
    for i in range(6):
        t = i / 6.0 * 2.0 * math.pi
        nod = math.sin(t)
        r8.append({
            "dy": -2.0 * max(0.0, nod),
            "tilt": -3.0 + 4.0 * nod,
            "eye_mode": "review" if i < 4 else "happy",
            "look_x": -0.25 if i < 3 else 0.15,
            "look_y": 0.15 * nod,
            "l_arm": -10.0 + 6.0 * nod,
            "l_arm_lift": 6.0,
            "r_arm": -38.0 - 6.0 * nod,
            "r_arm_lift": 4.0,
            "flask_tilt": -6.0 * nod,
            "liquid_tilt": 8.0 * nod,
            "toast_tilt": -2.0 + 2.0 * nod,
            "sparkles": [
                (-42.0, -48.0, 7.0 if i in (2, 3, 4) else 4.0, rgb(255, 226, 70)),
                (42.0, -44.0, 5.5 if i in (3, 4, 5) else 3.0, rgb(255, 240, 150)),
            ],
        })
    rows.append(r8 + [None, None])

    # Rows 9 & 10 (v2): 16 clockwise look-direction poses (0° = straight up / 12 o'clock)
    # Row 9: 0°, 22.5°, 45°, 67.5°, 90°, 112.5°, 135°, 157.5°
    # Row 10: 180°, 202.5°, 225°, 247.5°, 270°, 292.5°, 315°, 337.5°
    r9, r10 = [], []
    for k in range(16):
        deg = k * 22.5
        rad = math.radians(deg)
        # 0° is straight up (lx=0, ly=-1); 90° is right (lx=+1, ly=0); 180° is down (lx=0, ly=+1)
        lx = math.sin(rad)
        ly = -math.cos(rad)
        p = {
            "look_x": lx * 0.95,
            "look_y": ly * 0.95,
            "tilt": lx * 5.0,
            "dy": ly * 1.5,
            "toast_tilt": -4.0 + lx * 4.5,
            "liquid_tilt": -lx * 6.0,
        }
        if k < 8:
            r9.append(p)
        else:
            r10.append(p)
    rows.append(r9)
    rows.append(r10)

    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = build_all_rows()
    assert len(rows) == ROWS

    sheet = Image.new("RGBA", (COLS * CELL_W, ROWS * CELL_H), (0, 0, 0, 0))
    row_frames = []

    print(f"Rendering Milk Frog spritesheet ({COLS*CELL_W}x{ROWS*CELL_H}, {ROWS} rows)...")
    for r_idx, row in enumerate(rows):
        frames = []
        for c_idx, params in enumerate(row):
            if params is None:
                continue
            cell = draw_milk_frog(params)
            sheet.paste(cell, (c_idx * CELL_W, r_idx * CELL_H))
            frames.append(cell)
        row_frames.append(frames)
        print(f"  Row {r_idx:2d}: rendered {len(frames)} frames")

    # Save lossless/high-quality WebP spritesheet
    webp_path = OUT_DIR / "spritesheet.webp"
    sheet.save(webp_path, format="WEBP", lossless=True, quality=100, method=6)
    print(f"Saved {webp_path} ({webp_path.stat().st_size / 1024:.1f} KiB)")

    # Save pet.json (Codex Pets v2)
    manifest = {
        "id": "milk-frog",
        "displayName": "奶蛙",
        "description": "叼着吐司、背着书包、拎着紫色锥形瓶的科研奶蛙桌宠",
        "spriteVersionNumber": 2,
        "spritesheetPath": "spritesheet.webp",
    }
    manifest_path = OUT_DIR / "pet.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {manifest_path}")

    # Create a labeled preview contact sheet (dark neutral bg so transparency & silhouettes pop)
    row_names = [
        "0: idle (6)",
        "1: run-right (8)",
        "2: run-left (8)",
        "3: waving (4)",
        "4: jumping (5)",
        "5: failed (8)",
        "6: waiting (6)",
        "7: running (6)",
        "8: review (6)",
        "9: look 0-157° (8)",
        "10: look 180-337° (8)",
    ]
    preview = Image.new("RGBA", (COLS * CELL_W, ROWS * CELL_H), (36, 40, 52, 255))
    draw = ImageDraw.Draw(preview)
    for r_idx in range(ROWS):
        for c_idx in range(COLS):
            x0, y0 = c_idx * CELL_W, r_idx * CELL_H
            draw.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H - 1], outline=(62, 68, 86, 255))
    preview.alpha_composite(sheet)
    for r_idx, label in enumerate(row_names):
        draw.rectangle([4, r_idx * CELL_H + 4, 152, r_idx * CELL_H + 22], fill=(20, 22, 30, 200))
        draw.text((8, r_idx * CELL_H + 7), label, fill=(255, 240, 180, 255))
    preview_path = OUT_DIR / "preview_sheet.png"
    preview.convert("RGB").save(preview_path)
    print(f"Saved {preview_path}")

    # Save a zoomed-in 2x3 hero strip of key poses for crisp visual inspection
    hero_picks = [
        ("idle", row_frames[0][0]),
        ("run-right", row_frames[1][2]),
        ("waving", row_frames[3][1]),
        ("jumping", row_frames[4][2]),
        ("failed", row_frames[5][2]),
        ("running", row_frames[7][2]),
    ]
    hero = Image.new("RGBA", (CELL_W * 3, CELL_H * 2), (40, 44, 58, 255))
    hdraw = ImageDraw.Draw(hero)
    for idx, (name, im) in enumerate(hero_picks):
        gx, gy = (idx % 3) * CELL_W, (idx // 3) * CELL_H
        hero.alpha_composite(im, (gx, gy))
        hdraw.rectangle([gx + 6, gy + 6, gx + 96, gy + 24], fill=(20, 22, 30, 200))
        hdraw.text((gx + 10, gy + 9), name, fill=(255, 240, 180, 255))
    hero_path = OUT_DIR / "preview_hero.png"
    hero.convert("RGB").save(hero_path)
    print(f"Saved {hero_path}")


if __name__ == "__main__":
    main()
