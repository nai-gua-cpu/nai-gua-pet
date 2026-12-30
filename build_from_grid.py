#!/usr/bin/env python3
"""
Convert a 3x3 Nano Banana character action sheet (white background) into:
  1. Codex Pets v2 spritesheet (1536x2288 RGBA WebP, 11 rows x 8 cols) + pet.json
  2. Doubao PetAgent skin pack (skin.json, pet.png, eyes_half.png, eyes_closed.png)
  3. Doubao / universal animated GIFs (9 states + transparent pet.png)
  4. QA previews (preview_hero.png, preview_sheet.png)

Usage:
  python3 build_from_grid.py <input_3x3_image> <output_dir> \
      --id milk-frog --name "奶蛙" --desc "..." --skin-name "奶蛙 (nai-gua)"
"""

import argparse
import json
import math
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

CELL_W = 192
CELL_H = 208
COLS = 8
ROWS = 11


def remove_white_bg_floodfill(im_rgb: Image.Image, white_thresh: int = 238, soft_thresh: int = 212) -> Image.Image:
    """
    Remove exterior white background via BFS flood-fill from image borders,
    preserving interior white highlights (eye catchlights, glass flask, book pages).
    Applies smooth color-defringing along the outer 2px boundary to eliminate white halos.
    """
    arr = np.array(im_rgb.convert("RGB"), dtype=np.uint8)
    h, w, _ = arr.shape
    r, g, b = arr[..., 0].astype(np.int16), arr[..., 1].astype(np.int16), arr[..., 2].astype(np.int16)

    # A pixel is candidate background if bright & low-saturation (near-white)
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    sat = cmax - cmin
    is_bg_cand = (cmin >= white_thresh) & (sat <= 24)

    # BFS flood-fill from all 4 borders
    visited = np.zeros((h, w), dtype=bool)
    q = deque()

    for x in range(w):
        if is_bg_cand[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if is_bg_cand[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_bg_cand[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if is_bg_cand[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_cand[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    # Build alpha channel: 0 for flood-filled background, 255 for foreground
    alpha = np.where(visited, 0.0, 255.0).astype(np.float32)

    # Soften 2-pixel fringe adjacent to flood-filled background to remove white halo
    bg_mask = visited.astype(np.uint8) * 255
    bg_pil = Image.fromarray(bg_mask, mode="L")
    # Dilate background by 2px to find boundary pixels
    dil1 = np.array(bg_pil.filter(ImageFilter.MaxFilter(3))) > 0
    dil2 = np.array(bg_pil.filter(ImageFilter.MaxFilter(5))) > 0
    fringe = dil2 & (~visited)

    # For fringe pixels that are bright & desaturated, compute partial alpha and un-premultiply white
    f_arr = arr.astype(np.float32)
    lum = (0.299 * f_arr[..., 0] + 0.587 * f_arr[..., 1] + 0.114 * f_arr[..., 2])
    sat_f = (cmax - cmin).astype(np.float32)

    # Soft alpha ramp for near-white boundary pixels
    fringe_white = fringe & (lum > soft_thresh) & (sat_f < 55.0)
    t_white = np.clip((lum - soft_thresh) / (252.0 - soft_thresh), 0.0, 1.0)
    # Stronger fade on 1px immediate border
    immediate = dil1 & (~visited)
    fade = np.where(immediate, t_white ** 0.85, (t_white ** 1.5) * 0.65)
    alpha = np.where(fringe_white, np.clip((1.0 - fade) * 255.0, 0.0, 255.0), alpha)

    # Color decontamination (unmix white background contribution on semi-transparent fringe)
    a_norm = np.clip(alpha / 255.0, 0.0, 1.0)
    semi = fringe & (a_norm > 0.05) & (a_norm < 0.98)
    for ch in range(3):
        unmixed = (f_arr[..., ch] - 255.0 * (1.0 - a_norm)) / np.maximum(a_norm, 0.15)
        f_arr[..., ch] = np.where(semi, np.clip(unmixed, 0.0, 255.0), f_arr[..., ch])

    out = np.zeros((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.clip(f_arr + 0.5, 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(alpha + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGBA")


def split_3x3_grid(img_path: Path):
    """Split a 3x3 grid image into 9 tightly cropped RGBA sprites."""
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    cw, ch = w / 3.0, h / 3.0
    sprites = []
    for r in range(3):
        for c in range(3):
            x0 = int(round(c * cw))
            y0 = int(round(r * ch))
            x1 = int(round((c + 1) * cw))
            y1 = int(round((r + 1) * ch))
            cell = im.crop((x0, y0, x1, y1))
            rgba = remove_white_bg_floodfill(cell)
            bbox = rgba.getbbox()
            if bbox:
                rgba = rgba.crop(bbox)
            sprites.append(rgba)
    return sprites


def compose_frame(
    sprite: Image.Image,
    base_scale: float,
    dx: float = 0.0,
    dy: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    angle: float = 0.0,
    flip_h: bool = False,
    baseline_y: float = 194.0,
    shadow_scale: float = 1.0,
) -> Image.Image:
    """
    Place a sprite into a 192x208 RGBA cell with consistent scale, foot baseline,
    squash-and-stretch, rotation, optional horizontal flip, and subtle contact shadow.
    """
    sp = sprite.transpose(Image.FLIP_LEFT_RIGHT) if flip_h else sprite

    # Scale with squash & stretch
    nw = max(1, int(round(sp.width * base_scale * sx)))
    nh = max(1, int(round(sp.height * base_scale * sy)))
    sp_res = sp.resize((nw, nh), Image.Resampling.LANCZOS)

    if abs(angle) > 0.1:
        sp_res = sp_res.rotate(-angle, resample=Image.Resampling.BICUBIC, expand=True)

    # Ensure sprite fits cleanly inside 192x208 without clipping
    max_w, max_h = CELL_W - 8, CELL_H - 12
    if sp_res.width > max_w or sp_res.height > max_h:
        fit = min(max_w / sp_res.width, max_h / sp_res.height)
        sp_res = sp_res.resize(
            (max(1, int(round(sp_res.width * fit))), max(1, int(round(sp_res.height * fit)))),
            Image.Resampling.LANCZOS,
        )

    cell = Image.new("RGBA", (CELL_W, CELL_H), (0, 0, 0, 0))

    # Subtle soft ground shadow ellipse
    if shadow_scale > 0.05:
        sh = Image.new("RGBA", (CELL_W, CELL_H), (0, 0, 0, 0))
        d = ImageDraw.Draw(sh)
        rx = int(42 * shadow_scale)
        ry = int(8 * shadow_scale)
        cx = int(CELL_W * 0.5 + dx)
        cy = int(baseline_y + 1)
        d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=(30, 22, 12, int(44 * shadow_scale)))
        sh = sh.filter(ImageFilter.GaussianBlur(radius=4))
        cell.alpha_composite(sh)

    px = int(round((CELL_W - sp_res.width) * 0.5 + dx))
    py = int(round(baseline_y - sp_res.height + dy))
    # Clamp inside cell bounds so zero pixels bleed out
    px = max(2, min(CELL_W - sp_res.width - 2, px))
    py = max(2, min(CELL_H - sp_res.height - 2, py))

    cell.alpha_composite(sp_res, (px, py))
    return cell


def build_all_rows(sprites):
    """
    Map the 9 Nano Banana poses into all 11 Codex Pets v2 rows (8 cols each):
      sprites[0]: idle_open
      sprites[1]: idle_blink
      sprites[2]: run_a (right)
      sprites[3]: run_b (right)
      sprites[4]: waving
      sprites[5]: jumping
      sprites[6]: failed
      sprites[7]: working
      sprites[8]: review
    """
    s_idle, s_blink, s_run_a, s_run_b, s_wave, s_jump, s_fail, s_work, s_rev = sprites

    # Normalize scale based on idle_open height -> ~152 px tall inside 208 px cell
    base_scale = 152.0 / float(s_idle.height)

    rows = []

    # Row 0: idle (6 frames, cols 0-5)
    r0 = []
    for i in range(6):
        t = i / 6.0 * 2.0 * math.pi
        b = math.sin(t)
        sp = s_blink if i == 4 else s_idle
        r0.append(compose_frame(sp, base_scale, dy=-2.0 * b, sx=1.0 - 0.022 * b, sy=1.0 + 0.028 * b))
    rows.append(r0 + [None, None])

    # Row 1: running-right (8 frames, cols 0-7)
    r1_specs = [
        (s_run_a, -2.0, -2.0, 1.02, 0.98, 2.0, 0.95),
        (s_run_a,  0.0, -8.0, 0.98, 1.03, 5.0, 0.82),
        (s_run_b,  2.0, -11.0, 0.97, 1.04, 6.0, 0.76),
        (s_run_b,  1.0, -3.0, 1.03, 0.97, 3.0, 0.94),
        (s_run_a,  0.0,  0.0, 1.04, 0.96, 1.0, 1.00),
        (s_run_a, -1.0, -7.0, 0.98, 1.03, 4.5, 0.84),
        (s_run_b,  1.0, -12.0, 0.96, 1.05, 6.5, 0.74),
        (s_run_b, -1.0, -4.0, 1.02, 0.98, 2.5, 0.92),
    ]
    r1 = [compose_frame(sp, base_scale, dx=dx, dy=dy, sx=sx, sy=sy, angle=ang, shadow_scale=sh)
          for sp, dx, dy, sx, sy, ang, sh in r1_specs]
    rows.append(r1)

    # Row 2: running-left (8 frames, cols 0-7) - mirrored running-right
    r2 = [compose_frame(sp, base_scale, dx=-dx, dy=dy, sx=sx, sy=sy, angle=-ang, flip_h=True, shadow_scale=sh)
          for sp, dx, dy, sx, sy, ang, sh in r1_specs]
    rows.append(r2)

    # Row 3: waving (4 frames, cols 0-3)
    r3 = [
        compose_frame(s_wave, base_scale, dy=-2.0, sx=0.98, sy=1.02, angle=-4.0),
        compose_frame(s_wave, base_scale, dy=-6.0, sx=0.96, sy=1.04, angle=5.0, shadow_scale=0.88),
        compose_frame(s_wave, base_scale, dy=-2.0, sx=0.98, sy=1.02, angle=-5.0),
        compose_frame(s_wave, base_scale, dy=-5.0, sx=0.97, sy=1.03, angle=4.0, shadow_scale=0.90),
    ]
    rows.append(r3 + [None, None, None, None])

    # Row 4: jumping (5 frames, cols 0-4)
    r4 = [
        compose_frame(s_idle, base_scale, dy=3.0, sx=1.08, sy=0.91, shadow_scale=1.08),
        compose_frame(s_wave, base_scale, dy=-12.0, sx=0.94, sy=1.07, angle=-3.0, shadow_scale=0.78),
        compose_frame(s_jump, base_scale, dy=-22.0, sx=0.97, sy=1.04, angle=2.0, shadow_scale=0.60),
        compose_frame(s_jump, base_scale, dy=-11.0, sx=0.96, sy=1.04, angle=-2.0, shadow_scale=0.76),
        compose_frame(s_idle, base_scale, dy=2.5, sx=1.07, sy=0.92, shadow_scale=1.06),
    ]
    rows.append(r4 + [None, None, None])

    # Row 5: failed / error (8 frames, cols 0-7)
    r5 = []
    for i in range(8):
        t = i / 8.0 * 2.0 * math.pi
        shiver = 4.5 * math.sin(t * 2.0)
        wob = 5.0 * math.sin(t * 2.0)
        r5.append(compose_frame(s_fail, base_scale, dx=shiver, dy=1.5 * math.sin(t), sx=1.03, sy=0.97, angle=wob))
    rows.append(r5)

    # Row 6: waiting for input (6 frames, cols 0-5)
    r6 = []
    for i in range(6):
        t = i / 6.0 * 2.0 * math.pi
        sw = math.sin(t)
        sp = s_blink if i == 5 else s_idle
        r6.append(compose_frame(sp, base_scale, dx=2.5 * sw, dy=-2.5 * abs(sw), angle=4.0 * sw))
    rows.append(r6 + [None, None])

    # Row 7: running / active task (6 frames, cols 0-5)
    r7 = []
    for i in range(6):
        t = i / 6.0 * 2.0 * math.pi
        s = math.sin(t)
        r7.append(compose_frame(s_work, base_scale, dx=2.0 * s, dy=-4.0 * abs(s), sx=1.0 - 0.025 * abs(s), sy=1.0 + 0.03 * abs(s), angle=4.5 * s))
    rows.append(r7 + [None, None])

    # Row 8: review / task complete (6 frames, cols 0-5)
    r8 = []
    for i in range(6):
        t = i / 6.0 * 2.0 * math.pi
        nod = math.sin(t)
        r8.append(compose_frame(s_rev, base_scale, dy=-2.5 * max(0.0, nod), sx=1.0 - 0.018 * nod, sy=1.0 + 0.02 * nod, angle=3.0 * nod))
    rows.append(r8 + [None, None])

    # Rows 9 & 10 (v2): 16 clockwise look-direction poses (0° = straight up / 12 o'clock)
    r9, r10 = [], []
    for k in range(16):
        deg = k * 22.5
        rad = math.radians(deg)
        lx = math.sin(rad)   # +1 right, -1 left
        ly = -math.cos(rad)  # -1 up, +1 down
        # Gently blend orientation using idle_open (with subtle lean & squash)
        # Flip slightly when looking hard left vs right for livelier cursor feel
        frame = compose_frame(
            s_idle,
            base_scale,
            dx=lx * 4.5,
            dy=ly * 2.5 - (1.5 if ly < 0 else 0.0),
            sx=1.0 - 0.02 * abs(ly),
            sy=1.0 + 0.025 * (-ly),
            angle=lx * 6.5,
        )
        if k < 8:
            r9.append(frame)
        else:
            r10.append(frame)
    rows.append(r9)
    rows.append(r10)

    return rows, s_idle, s_blink


def save_transparent_gif(frames, out_path: Path, duration: int):
    pal_frames = []
    for crop in frames:
        alpha = crop.getchannel("A")
        p_img = crop.convert("RGB").quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        mask = Image.eval(alpha, lambda a: 255 if a <= 128 else 0)
        p_img.paste(255, mask)
        p_img.info["transparency"] = 255
        pal_frames.append(p_img)
    pal_frames[0].save(
        out_path,
        save_all=True,
        append_images=pal_frames[1:],
        duration=duration,
        loop=0,
        disposal=2,
        transparency=255,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input_grid", type=Path)
    ap.add_argument("output_dir", type=Path)
    ap.add_argument("--id", default="milk-frog")
    ap.add_argument("--name", default="奶蛙")
    ap.add_argument("--desc", default="基于 nai-gua 形象制作的 3D 黏土风科研奶蛙桌宠")
    ap.add_argument("--skin-name", default="奶蛙 (nai-gua)")
    ap.add_argument("--skin-dir-name", default="nai-gua")
    args = ap.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Extracting 3x3 poses from {args.input_grid} ...")
    sprites = split_3x3_grid(args.input_grid)
    for idx, sp in enumerate(sprites):
        print(f"  Pose {idx}: {sp.size}")

    rows, s_idle, s_blink = build_all_rows(sprites)

    # Assemble 1536x2288 spritesheet.webp
    sheet = Image.new("RGBA", (COLS * CELL_W, ROWS * CELL_H), (0, 0, 0, 0))
    for r_idx, row in enumerate(rows):
        for c_idx, cell in enumerate(row):
            if cell is not None:
                sheet.paste(cell, (c_idx * CELL_W, r_idx * CELL_H))

    webp_path = out_dir / "spritesheet.webp"
    sheet.save(webp_path, format="WEBP", quality=92, method=6)
    print(f"Saved {webp_path} ({webp_path.stat().st_size / 1024:.1f} KiB)")

    manifest = {
        "id": args.id,
        "displayName": args.name,
        "description": args.desc,
        "spriteVersionNumber": 2,
        "spritesheetPath": "spritesheet.webp",
    }
    (out_dir / "pet.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Save Doubao PetAgent skin pack (high-res pet.png + eyes_half.png + eyes_closed.png)
    pa_dir = out_dir / "doubao-pet" / "pet-agent" / args.skin_dir_name
    pa_dir.mkdir(parents=True, exist_ok=True)

    # Normalize idle & blink onto a clean 384x416 canvas so PetAgent blink frames align pixel-for-pixel
    def to_hires(sp: Image.Image) -> Image.Image:
        sc = 340.0 / float(s_idle.height)
        nw, nh = int(round(sp.width * sc)), int(round(sp.height * sc))
        res = sp.resize((nw, nh), Image.Resampling.LANCZOS)
        bg = Image.new("RGBA", (384, 416), (0, 0, 0, 0))
        bg.alpha_composite(res, ((384 - nw) // 2, 396 - nh))
        return bg

    hi_open = to_hires(s_idle)
    hi_closed = to_hires(s_blink)
    hi_half = Image.blend(hi_open, hi_closed, 0.5)

    hi_open.save(pa_dir / "pet.png")
    hi_half.save(pa_dir / "eyes_half.png")
    hi_closed.save(pa_dir / "eyes_closed.png")

    skin_json = {
        "name": args.skin_name,
        "desc": args.desc,
        "theme": {"mode": "light", "accent": "#f0a800"},
        "rig": {"blink": True},
    }
    (pa_dir / "skin.json").write_text(json.dumps(skin_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Save Doubao / universal animated GIFs
    anim_dir = out_dir / "doubao-pet" / "animations"
    anim_dir.mkdir(parents=True, exist_ok=True)
    hi_open.save(anim_dir / "pet.png")

    gif_specs = [
        ("idle", 0, 150),
        ("running-right", 1, 95),
        ("running-left", 2, 95),
        ("waving", 3, 140),
        ("jumping", 4, 115),
        ("failed", 5, 100),
        ("waiting", 6, 160),
        ("working", 7, 110),
        ("review", 8, 140),
    ]
    for gname, r_idx, dur in gif_specs:
        frames = [f for f in rows[r_idx] if f is not None]
        save_transparent_gif(frames, anim_dir / f"{gname}.gif", dur)

    # QA previews on dark neutral backdrop (to expose any white fringe immediately!)
    row_names = [
        "0: idle (6)",
        "1: run-right (8)",
        "2: run-left (8)",
        "3: waving (4)",
        "4: jumping (5)",
        "5: failed (8)",
        "6: waiting (6)",
        "7: working (6)",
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
    preview.convert("RGB").save(out_dir / "preview_sheet.png")

    hero_picks = [
        ("idle", rows[0][0]),
        ("run-right", rows[1][2]),
        ("waving", rows[3][1]),
        ("jumping", rows[4][2]),
        ("failed", rows[5][2]),
        ("working", rows[7][2]),
    ]
    hero = Image.new("RGBA", (CELL_W * 3, CELL_H * 2), (40, 44, 58, 255))
    hdraw = ImageDraw.Draw(hero)
    for idx, (label, im) in enumerate(hero_picks):
        gx, gy = (idx % 3) * CELL_W, (idx // 3) * CELL_H
        hero.alpha_composite(im, (gx, gy))
        hdraw.rectangle([gx + 6, gy + 6, gx + 96, gy + 24], fill=(20, 22, 30, 200))
        hdraw.text((gx + 10, gy + 9), label, fill=(255, 240, 180, 255))
    hero.convert("RGB").save(out_dir / "preview_hero.png")
    print("Done! All Codex + Doubao assets and QA previews generated.")


if __name__ == "__main__":
    main()
