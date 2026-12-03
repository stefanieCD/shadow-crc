# -*- coding: utf-8 -*-
"""Generate crisp, 2x-supersampled publication figures for V5 Frozen Final locked results using PIL."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figs"
FIGS.mkdir(exist_ok=True)
RES = ROOT / "results"

a1 = json.loads((RES / "v5_frozen_final_a1.json").read_text())
a2 = json.loads((RES / "v5_frozen_final_a2.json").read_text())
pl = json.loads((RES / "v5_pareto_and_latency.json").read_text())

def _font_file(candidates):
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    return candidates[-1]

REG_FONT = _font_file([
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
])
BOLD_FONT = _font_file([
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
])


def get_font(size, bold=False):
    path = BOLD_FONT if bold else REG_FONT
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def draw_dashed_line(draw, p0, p1, color, width=2, dash=12, gap=8):
    x0, y0 = p0
    x1, y1 = p1
    dist = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if dist < 1e-6:
        return
    dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
    cur = 0.0
    while cur < dist:
        nxt = min(dist, cur + dash)
        draw.line([(x0 + dx * cur, y0 + dy * cur), (x0 + dx * nxt, y0 + dy * nxt)], fill=color, width=width)
        cur += dash + gap


def text_centered(draw, xy, txt, font, fill, anchor="mm"):
    draw.text(xy, txt, font=font, fill=fill, anchor=anchor)


def render_locked_comparison():
    S = 2  # 2x supersampling
    W, H = 1360 * S, 900 * S
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    f_title = get_font(16 * S, bold=True)
    f_sub = get_font(12 * S, bold=True)
    f_lbl = get_font(11 * S, bold=False)
    f_sm = get_font(10 * S, bold=False)
    f_smb = get_font(10 * S, bold=True)

    C_V3 = (141, 160, 203)
    C_V4 = (252, 141, 98)
    C_V5 = (27, 158, 119)
    C_GRID = (225, 228, 232)
    C_TXT = (35, 42, 50)
    C_MUT = (105, 115, 125)

    def draw_panel(top_y, bot_y, title, labels, v3, v4, v5, v5_ci, ymin, ymax, split_idx, legend_labels, sec_notes):
        left_x, right_x = 95 * S, W - 35 * S
        text_centered(draw, ((left_x + right_x) / 2, top_y - 38 * S), title, f_title, C_TXT)

        def ymap(val):
            return bot_y - (val - ymin) / (ymax - ymin) * (bot_y - top_y)

        # Horizontal grid & y-ticks
        step = 5
        yticks = list(range(int(ymin // step) * step, int(ymax) + 1, step))
        for yt in yticks:
            if yt < ymin or yt > ymax:
                continue
            yy = ymap(yt)
            col = (70, 75, 82) if yt == 0 else C_GRID
            lw = 2 * S if yt == 0 else 1 * S
            draw.line([(left_x, yy), (right_x, yy)], fill=col, width=lw)
            draw.text((left_x - 10 * S, yy), f"{yt:+d}" if yt != 0 else "0", font=f_lbl, fill=C_MUT, anchor="rm")

        draw.rectangle([left_x, top_y, right_x, bot_y], outline=(160, 166, 173), width=1 * S)
        # Y-axis caption
        draw.text((20 * S, (top_y + bot_y) / 2), "dT (slots)\n<0 faster", font=f_smb, fill=C_TXT, anchor="lm")

        n = len(labels)
        slot_w = (right_x - left_x) / n
        bw = slot_w * 0.25
        y0 = ymap(0.0)

        # Split line
        sx = left_x + split_idx * slot_w
        draw_dashed_line(draw, (sx, top_y), (sx, bot_y), (140, 145, 155), width=2 * S, dash=10 * S, gap=7 * S)
        for txt, cx_idx in sec_notes:
            text_centered(draw, (left_x + cx_idx * slot_w, top_y + 18 * S), txt, f_sub, (44, 62, 80))

        for i in range(n):
            cx = left_x + (i + 0.5) * slot_w
            for off, val, col in [(-bw, v3[i], C_V3), (0.0, v4[i], C_V4), (bw, v5[i], C_V5)]:
                yv = ymap(max(ymin, min(ymax, val)))
                y_top, y_bot = min(y0, yv), max(y0, yv)
                draw.rectangle([cx + off - bw * 0.46, y_top, cx + off + bw * 0.46, y_bot], fill=col, outline=(255, 255, 255), width=1)
            # 95% CI error bar on V5
            lo = ymap(max(ymin, v5[i] - v5_ci[i]))
            hi = ymap(min(ymax, v5[i] + v5_ci[i]))
            ex = cx + bw
            draw.line([(ex, lo), (ex, hi)], fill=(20, 60, 48), width=2 * S)
            draw.line([(ex - 4 * S, lo), (ex + 4 * S, lo)], fill=(20, 60, 48), width=2 * S)
            draw.line([(ex - 4 * S, hi), (ex + 4 * S, hi)], fill=(20, 60, 48), width=2 * S)
            # Value annotation for V5
            vy_lbl = ymap(v5[i]) + (12 * S if v5[i] < 0 else -12 * S)
            vy_lbl = max(top_y + 34 * S, min(bot_y - 12 * S, vy_lbl))
            text_centered(draw, (ex, vy_lbl), f"{v5[i]:+.1f}", f_smb, (12, 88, 65))
            # X-tick label
            text_centered(draw, (cx, bot_y + 16 * S), labels[i], f_sm, C_TXT)

        # Legend bar cleanly ABOVE the plot box (zero overlap with bars or error bars!)
        lx = left_x
        ly = top_y - 16 * S
        cur_x = lx
        for col, ltxt in zip([C_V3, C_V4, C_V5], legend_labels):
            draw.rectangle([cur_x, ly - 6 * S, cur_x + 16 * S, ly + 6 * S], fill=col)
            draw.text((cur_x + 22 * S, ly), ltxt, font=f_smb, fill=C_TXT, anchor="lm")
            cur_x += (len(ltxt) * 6.4 + 42) * S

    labels_a1 = [f"{'S' if s['task']=='search' else 'R'}-d{s['dl_delay']}-l{s['dl_loss']:.1f}" for s in a1]
    draw_panel(
        76 * S, 415 * S,
        "Phase A-1 Locked Benign Benchmark (12 conditions x 160 untouched seeds = 1,920 eps/method)",
        labels_a1,
        [s["methods"]["V3_Ours_CRC"]["delta_T"] for s in a1],
        [s["methods"]["V4_Ours_Full_CRC"]["delta_T"] for s in a1],
        [s["methods"]["V5_Ours_Full_CRC"]["delta_T"] for s in a1],
        [s["methods"]["V5_Ours_Full_CRC"]["ci95"] for s in a1],
        ymin=-17.0, ymax=12.5, split_idx=6,
        legend_labels=[
            "V3 CRC (mean -1.90, p=0.061)",
            "V4 Full CRC (mean -0.47, p=0.644)",
            "V5 Frozen CRC (mean -3.55, p=1.49e-4, 11/12 faster, 12/12 risk<=5%)",
        ],
        sec_notes=[("SEARCH: V4 +2.02 -> V5 -2.18", 3.0), ("RESCUE: V4 -2.96 -> V5 -4.91", 9.0)],
    )

    labels_a2 = [f"{'S' if s['task']=='search' else 'R'}-{s['attack'].replace('burst_blackout','blackout').replace('selective20','sel20')}" for s in a2]
    draw_panel(
        525 * S, 855 * S,
        "Phase A-2 Locked Attack Benchmark (8 attacks x 100 untouched seeds = 800 eps/method, ZERO Re-Calibration)",
        labels_a2,
        [s["methods"]["V3_Ours_CRC"]["delta_T"] for s in a2],
        [s["methods"]["V4_Ours_Full_CRC"]["delta_T"] for s in a2],
        [s["methods"]["V5_Ours_Full_CRC"]["delta_T"] for s in a2],
        [s["methods"]["V5_Ours_Full_CRC"]["ci95"] for s in a2],
        ymin=-25.5, ymax=11.0, split_idx=4,
        legend_labels=[
            "V3 CRC (mean -4.24)",
            "V4 Full CRC (mean -4.20, 6/8 risk<=5%)",
            "V5 Frozen CRC (mean -7.35, p=8.45e-7, 8/8 risk<=5% & cov>=90%)",
        ],
        sec_notes=[("SEARCH Attacks (V4 -3.63 -> V5 -8.02)", 2.0), ("RESCUE Attacks (V4 -4.77 -> V5 -6.68)", 6.0)],
    )

    out = FIGS / "fig3_locked_comparison.png"
    img.resize((W // S, H // S), Image.LANCZOS).save(out, dpi=(160, 160))
    return out


def render_pareto_ablation():
    S = 2
    W, H = 1440 * S, 480 * S
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    f_title = get_font(14 * S, bold=True)
    f_lbl = get_font(10.5 * S, bold=False)
    f_lb = get_font(10.5 * S, bold=True)
    f_sm = get_font(9.5 * S, bold=False)
    f_smb = get_font(9.5 * S, bold=True)
    C_TXT = (35, 42, 50)
    C_MUT = (105, 115, 125)
    C_GRID = (228, 232, 236)
    COLS = [(31, 119, 180), (214, 39, 40), (27, 158, 119)]

    # --- Panel A: Empirical Risk vs Target alpha ---
    ax0, ax1, ay0, ay1 = 75 * S, 455 * S, 55 * S, 405 * S
    text_centered(draw, ((ax0 + ax1) / 2, 28 * S), "(a) Finite-Sample Risk Control (12/12 <= alpha)", f_title, C_TXT)
    xmin, xmax, ymin, ymax = 0.0, 0.14, 0.0, 0.14

    def mapA(x, y):
        return (ax0 + (x - xmin) / (xmax - xmin) * (ax1 - ax0),
                ay1 - (y - ymin) / (ymax - ymin) * (ay1 - ay0))

    # Safe shaded triangle
    draw.polygon([mapA(0, 0), mapA(0.14, 0), mapA(0.14, 0.14)], fill=(235, 250, 240))
    for v in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]:
        px, _ = mapA(v, 0)
        _, py = mapA(0, v)
        draw.line([(px, ay0), (px, ay1)], fill=C_GRID, width=1 * S)
        draw.line([(ax0, py), (ax1, py)], fill=C_GRID, width=1 * S)
        text_centered(draw, (px, ay1 + 14 * S), f"{v:.2f}", f_sm, C_MUT)
        draw.text((ax0 - 8 * S, py), f"{v:.2f}", font=f_sm, fill=C_MUT, anchor="rm")
    draw_dashed_line(draw, mapA(0, 0), mapA(0.14, 0.14), (60, 65, 70), width=2 * S, dash=10 * S, gap=6 * S)
    draw.rectangle([ax0, ay0, ax1, ay1], outline=(150, 156, 162), width=1 * S)
    text_centered(draw, ((ax0 + ax1) / 2, ay1 + 36 * S), "Target CRC Risk Budget alpha", f_lb, C_TXT)
    draw.text((14 * S, (ay0 + ay1) / 2), "Emp.\nRisk", font=f_lb, fill=C_TXT, anchor="lm")

    for idx, reg in enumerate(pl["pareto"]):
        pts = [p for p in reg["points"] if p["alpha"] < 0.5]
        coords = [mapA(p["alpha"], p["test_risk"]) for p in pts]
        draw.line(coords, fill=COLS[idx], width=3 * S)
        for px, py in coords:
            draw.ellipse([px - 5 * S, py - 5 * S, px + 5 * S, py + 5 * S], fill=COLS[idx], outline="white", width=1 * S)

    # Legend A
    ly = ay0 + 16 * S
    for idx, reg in enumerate(pl["pareto"]):
        nm = f"{reg['task'].upper()} d={reg['dl']} {reg['attack']}"
        draw.line([(ax0 + 12 * S, ly), (ax0 + 32 * S, ly)], fill=COLS[idx], width=3 * S)
        draw.text((ax0 + 38 * S, ly), nm, font=f_sm, fill=C_TXT, anchor="lm")
        ly += 18 * S

    # --- Panel B: Risk-Efficiency Pareto Frontier ---
    bx0, bx1, by0, by1 = 535 * S, 930 * S, 55 * S, 405 * S
    text_centered(draw, ((bx0 + bx1) / 2, 28 * S), "(b) Risk-Efficiency Pareto Frontier (ring = a=0.05)", f_title, C_TXT)
    bxmin, bxmax, bymin, bymax = 0.0, 19.0, 0.0, 18.0

    def mapB(x, y):
        return (bx0 + (x - bxmin) / (bxmax - bxmin) * (bx1 - bx0),
                by1 - (y - bymin) / (bymax - bymin) * (by1 - by0))

    for v in [2, 5, 8, 12, 16]:
        px, _ = mapB(v, 0)
        draw.line([(px, by0), (px, by1)], fill=C_GRID, width=1 * S)
        text_centered(draw, (px, by1 + 14 * S), f"{v}%", f_sm, C_MUT)
    for v in [0, 4, 8, 12, 16]:
        _, py = mapB(0, v)
        draw.line([(bx0, py), (bx1, py)], fill=C_GRID, width=1 * S)
        draw.text((bx0 - 8 * S, py), f"+{v}" if v > 0 else "0", font=f_sm, fill=C_MUT, anchor="rm")
    p5x, _ = mapB(5.0, 0)
    draw_dashed_line(draw, (p5x, by0), (p5x, by1), (200, 35, 55), width=2 * S, dash=8 * S, gap=6 * S)
    draw.text((p5x + 6 * S, by0 + 14 * S), "5% limit", font=f_smb, fill=(200, 35, 55), anchor="lm")
    draw.rectangle([bx0, by0, bx1, by1], outline=(150, 156, 162), width=1 * S)
    text_centered(draw, ((bx0 + bx1) / 2, by1 + 36 * S), "Empirical Harmful-Adoption Risk (%)", f_lb, C_TXT)
    draw.text((472 * S, (by0 + by1) / 2), "Speedup\n-dT", font=f_lb, fill=C_TXT, anchor="lm")

    for idx, reg in enumerate(pl["pareto"]):
        pts = reg["points"]
        coords = [mapB(p["test_risk"] * 100.0, -p["delta_T"]) for p in pts]
        draw.line(coords, fill=COLS[idx], width=3 * S)
        for p, (px, py) in zip(pts, coords):
            draw.ellipse([px - 4.5 * S, py - 4.5 * S, px + 4.5 * S, py + 4.5 * S], fill=COLS[idx], outline="white", width=1 * S)
            if abs(p["alpha"] - 0.05) < 1e-6:
                draw.ellipse([px - 9 * S, py - 9 * S, px + 9 * S, py + 9 * S], outline=COLS[idx], width=5)

    # --- Panel C: Locked Attack Ablation (Speedup + Risk) ---
    cx0, cx1, cy0, cy1 = 1015 * S, 1390 * S, 55 * S, 405 * S
    text_centered(draw, ((cx0 + cx1) / 2, 28 * S), "(c) Locked A-2 Security Ablation (8 attacks)", f_title, C_TXT)
    ab_names = ["V4\nFull", "V5\nNoAR", "V5\nNoCons", "V5\nNoGate", "V5\nFull CRC"]
    ab_keys = ["V4_Ours_Full_CRC", "V5_No_AntiReplay", "V5_No_ConsistencyCheck", "V5_NoGate", "V5_Ours_Full_CRC"]
    ab_spd = [-np.mean([s["methods"][k]["delta_T"] for s in a2]) for k in ab_keys]
    ab_rsk = [np.mean([s["methods"][k]["test_harmful_risk"] for s in a2]) * 100.0 for k in ab_keys]
    ab_pass = [sum(1 for s in a2 if s["methods"][k]["test_harmful_risk"] <= 0.05) for k in ab_keys]
    bar_cols = [(252, 141, 98), (158, 202, 225), (253, 174, 107), (227, 74, 51), (27, 158, 119)]

    cymax = 13.0
    for v in [0, 3, 6, 9, 12]:
        yy = cy1 - (v / cymax) * (cy1 - cy0)
        draw.line([(cx0, yy), (cx1, yy)], fill=C_GRID, width=1 * S)
        draw.text((cx0 - 8 * S, yy), f"{v}", font=f_sm, fill=C_MUT, anchor="rm")
    # Right-axis risk ticks (0..16%)
    rmax = 16.0
    for rv in [0, 5, 10, 15]:
        yr = cy1 - (rv / rmax) * (cy1 - cy0)
        draw.text((cx1 + 6 * S, yr), f"{rv}%", font=f_sm, fill=(180, 30, 45) if rv == 5 else C_MUT, anchor="lm")
    draw.rectangle([cx0, cy0, cx1, cy1], outline=(150, 156, 162), width=1 * S)
    draw.text((955 * S, (cy0 + cy1) / 2), "Speedup\n-dT", font=f_lb, fill=C_TXT, anchor="lm")

    sw = (cx1 - cx0) / len(ab_names)
    rsk_pts = []
    for i, (nm, sp, rk, ps, col) in enumerate(zip(ab_names, ab_spd, ab_rsk, ab_pass, bar_cols)):
        cx = cx0 + (i + 0.5) * sw
        yb = cy1 - (sp / cymax) * (cy1 - cy0)
        draw.rectangle([cx - sw * 0.30, yb, cx + sw * 0.30, cy1], fill=col)
        yr = cy1 - (rk / rmax) * (cy1 - cy0)
        rsk_pts.append((cx, yr))
        # Place bar value cleanly without colliding with risk marker
        if abs(yr - (yb - 16 * S)) < 26 * S:
            text_centered(draw, (cx, yb + 24 * S), f"+{sp:.2f}\n({ps}/8<=5%)", f_smb, "white")
        else:
            text_centered(draw, (cx, yb - 16 * S), f"+{sp:.2f}\n({ps}/8<=5%)", f_smb, C_TXT)
        text_centered(draw, (cx, cy1 + 20 * S), nm, f_sm, C_TXT)
    y5 = cy1 - (5.0 / rmax) * (cy1 - cy0)
    draw_dashed_line(draw, (cx0, y5), (cx1, y5), (200, 35, 55), width=2 * S, dash=8 * S, gap=6 * S)
    draw.line(rsk_pts, fill=(30, 30, 30), width=5)
    for i, ((px, py), rk) in enumerate(zip(rsk_pts, ab_rsk)):
        draw.ellipse([px - 4.5 * S, py - 4.5 * S, px + 4.5 * S, py + 4.5 * S], fill=(30, 30, 30), outline="white", width=1 * S)
        yoff = -14 * S if rk > 10.0 else 14 * S
        draw.text((px, py + yoff), f"{rk:.1f}%", font=f_smb, fill=(180, 20, 35) if rk > 5.0 else (15, 95, 65), anchor="mm")

    out = FIGS / "fig4_pareto_ablation.png"
    img.resize((W // S, H // S), Image.LANCZOS).save(out, dpi=(160, 160))
    return out


if __name__ == "__main__":
    p1 = render_locked_comparison()
    p2 = render_pareto_ablation()
    print(f"Saved:\n  {p1}\n  {p2}")
