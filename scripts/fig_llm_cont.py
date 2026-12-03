# -*- coding: utf-8 -*-
"""Generate 2x-supersampled PIL publication figure for V5 Phase B LLM + Env2 ContCoop2D-V5."""
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figs"
FIGS.mkdir(exist_ok=True)
RES = ROOT / "results"

llm_d = json.loads((RES / "v5_phase_b_local_mlx.json").read_text())
c120 = json.loads((RES / "v5_cont2d_locked_120seeds.json").read_text())
cllm = json.loads((RES / "v5_cont2d_llm_mlx.json").read_text())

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
    try:
        return ImageFont.truetype(BOLD_FONT if bold else REG_FONT, size)
    except Exception:
        return ImageFont.load_default()


def draw_dashed(draw, p0, p1, color, width=2, dash=10, gap=6):
    x0, y0 = p0; x1, y1 = p1
    d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
    if d < 1e-6: return
    dx, dy = (x1 - x0) / d, (y1 - y0) / d
    cur = 0.0
    while cur < d:
        nxt = min(d, cur + dash)
        draw.line([(x0 + dx * cur, y0 + dy * cur), (x0 + dx * nxt, y0 + dy * nxt)], fill=color, width=width)
        cur += dash + gap


def render_llm_and_cont():
    S = 2
    W, H = 1440 * S, 520 * S
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    f_title = get_font(14 * S, bold=True)
    f_lb = get_font(10.5 * S, bold=True)
    f_sm = get_font(9.5 * S, bold=False)
    f_smb = get_font(9.5 * S, bold=True)

    C_TXT = (35, 42, 50)
    C_MUT = (105, 115, 125)
    C_GRID = (228, 232, 236)
    C_1L = (141, 160, 203)
    C_V4 = (252, 141, 98)
    C_V5 = (27, 158, 119)
    C_OR = (120, 128, 138)

    # --- Panel A: Discrete Phase B Frozen LLM (3 Models, 5 Settings + Pooled n=72) ---
    ax0, ax1, ay0, ay1 = 78 * S, 760 * S, 80 * S, 445 * S
    draw.text(((ax0 + ax1) / 2, 26 * S), "(a) Discrete GOSC Phase B: Local MLX Frozen-LLM Teams (n=72 locked eps/method)",
              font=f_title, fill=C_TXT, anchor="mm")

    # Legend above Panel A
    lx, ly = ax0, 56 * S
    for col, ltxt in [(C_1L, "1-Line (+15.2% tok)"), (C_V4, "V4 Compact (-0.0%)"),
                      (C_V5, "V5 Frozen Compact (-0.1% tok, p=0.0032)"), (C_OR, "LLM Oracle")]:
        draw.rectangle([lx, ly - 6 * S, lx + 14 * S, ly + 6 * S], fill=col)
        draw.text((lx + 20 * S, ly), ltxt, font=f_smb, fill=C_TXT, anchor="lm")
        lx += (len(ltxt) * 6.3 + 32) * S

    labels_a = ["Qwen3-4B\nd15 l.5", "Qwen3-4B\nReplay", "Llama3-8B\nd15 l.5", "Llama3-8B\nReplay", "Phi4-14B\nd15 l.5", "POOLED\n(n=72)"]
    raw = llm_d["raw"]
    by_k = {(r["model"], r["dl_delay"], r["attack"], r["seed"], r["mode"]): r for r in raw}
    pairs = sorted({(r["model"], r["dl_delay"], r["attack"], r["seed"]) for r in raw})

    def pooled_dt(m):
        return float(np.mean([by_k[(mo, dl, atk, s, m)]["T"] - by_k[(mo, dl, atk, s, "GOSC_Original")]["T"] for (mo, dl, atk, s) in pairs]))

    s_list = llm_d["summaries"]
    v1l = [s["methods"]["Concise_1Line_Concat"]["delta_T"] for s in s_list] + [pooled_dt("Concise_1Line_Concat")]
    vv4 = [s["methods"]["Ours_V4_Compact"]["delta_T"] for s in s_list] + [pooled_dt("Ours_V4_Compact")]
    vv5 = [s["methods"]["Ours_V5_Compact"]["delta_T"] for s in s_list] + [pooled_dt("Ours_V5_Compact")]
    vor = [s["methods"]["LLM_Oracle_TM"]["delta_T"] for s in s_list] + [pooled_dt("LLM_Oracle_TM")]

    ymin, ymax = -42.0, 14.0
    def ymapA(v): return ay1 - (v - ymin) / (ymax - ymin) * (ay1 - ay0)

    for yt in [-40, -30, -20, -10, 0, 10]:
        yy = ymapA(yt)
        draw.line([(ax0, yy), (ax1, yy)], fill=(65, 70, 78) if yt == 0 else C_GRID, width=2 * S if yt == 0 else 1 * S)
        draw.text((ax0 - 8 * S, yy), f"{yt:+d}" if yt != 0 else "0", font=f_sm, fill=C_MUT, anchor="rm")
    draw.rectangle([ax0, ay0, ax1, ay1], outline=(155, 162, 168), width=1 * S)
    draw.text((14 * S, (ay0 + ay1) / 2), "dT (slots)\n<0 faster", font=f_lb, fill=C_TXT, anchor="lm")

    sw = (ax1 - ax0) / len(labels_a)
    draw_dashed(draw, (ax0 + 5 * sw, ay0), (ax0 + 5 * sw, ay1), (130, 136, 144), width=2 * S)
    y0 = ymapA(0.0)
    bw = sw * 0.19
    for i in range(len(labels_a)):
        cx = ax0 + (i + 0.5) * sw
        for off, val, col in [(-1.5 * bw, v1l[i], C_1L), (-0.5 * bw, vv4[i], C_V4), (0.5 * bw, vv5[i], C_V5), (1.5 * bw, vor[i], C_OR)]:
            yv = ymapA(max(ymin, min(ymax, val)))
            draw.rectangle([cx + off - bw * 0.45, min(y0, yv), cx + off + bw * 0.45, max(y0, yv)], fill=col)
        # Annotate V5 bar
        yv5 = ymapA(vv5[i]) + (11 * S if vv5[i] < 0 else -11 * S)
        draw.text((cx + 0.5 * bw, max(ay0 + 10 * S, min(ay1 - 10 * S, yv5))), f"{vv5[i]:+.1f}", font=f_smb, fill=(10, 90, 65), anchor="mm")
        draw.text((cx, ay1 + 20 * S), labels_a[i], font=f_sm, fill=C_TXT, anchor="mm")

    # --- Panel B: Env2 Continuous 2D (5 Locked 120-Seed Scenarios + Continuous LLM Pooled n=32) ---
    bx0, bx1, by0, by1 = 835 * S, 1415 * S, 80 * S, 445 * S
    draw.text(((bx0 + bx1) / 2, 26 * S), "(b) Env2 ContCoop2D-V5: 120-Seed Planner (5 scen) & MLX LLM (n=32)",
              font=f_title, fill=C_TXT, anchor="mm")

    lx, ly = bx0, 56 * S
    for col, ltxt in [(C_V4, "V4 WCRC (-2.49)"), (C_1L, "V5 FixedCRC (-2.92, 3/5 Holm)"), (C_V5, "V5 Full WCRC (-2.95, p=2.9e-4)")]:
        draw.rectangle([lx, ly - 6 * S, lx + 14 * S, ly + 6 * S], fill=col)
        draw.text((lx + 20 * S, ly), ltxt, font=f_smb, fill=C_TXT, anchor="lm")
        lx += (len(ltxt) * 6.3 + 28) * S

    labels_b = ["Benign\nd8 l0", "Benign\nd12 l.5", "Replay\nAtk", "Blackout\nShift", "Adapt\nDrift", "LLM\n(n=32)"]
    # Pull continuous LLM pooled V4 vs V5 vs 1-Line
    c_raw = cllm["raw"]
    cbk = {(r["model"], r["seed"], r["mode"]): r for r in c_raw}
    cpairs = sorted({(r["model"], r["seed"]) for r in c_raw})
    def c_pool(m):
        return float(np.mean([cbk[(mo, s, m)]["T"] - cbk[(mo, s, "Baseline_Stale")]["T"] for (mo, s) in cpairs]))

    b_v4 = [sc["methods"]["V4_Ours_Full_WCRC"]["delta_T"] for sc in c120] + [c_pool("V4_InPlace_WCRC")]
    b_fc = [sc["methods"]["V5_FixedCRC"]["delta_T"] for sc in c120] + [c_pool("Concise_1Line_Append")]
    b_v5 = [sc["methods"]["V5_Ours_Full_WCRC"]["delta_T"] for sc in c120] + [c_pool("V5_InPlace_WCRC")]

    bymin, bymax = -9.0, 4.5
    def ymapB(v): return by1 - (v - bymin) / (bymax - bymin) * (by1 - by0)

    for yt in [-8, -6, -4, -2, 0, 2, 4]:
        yy = ymapB(yt)
        draw.line([(bx0, yy), (bx1, yy)], fill=(65, 70, 78) if yt == 0 else C_GRID, width=2 * S if yt == 0 else 1 * S)
        draw.text((bx0 - 8 * S, yy), f"{yt:+d}" if yt != 0 else "0", font=f_sm, fill=C_MUT, anchor="rm")
    draw.rectangle([bx0, by0, bx1, by1], outline=(155, 162, 168), width=1 * S)

    swb = (bx1 - bx0) / len(labels_b)
    draw_dashed(draw, (bx0 + 5 * swb, by0), (bx0 + 5 * swb, by1), (130, 136, 144), width=2 * S)
    y0b = ymapB(0.0)
    bwb = swb * 0.24
    for i in range(len(labels_b)):
        cx = bx0 + (i + 0.5) * swb
        for off, val, col in [(-bwb, b_v4[i], C_V4), (0.0, b_fc[i], C_1L), (bwb, b_v5[i], C_V5)]:
            yv = ymapB(max(bymin, min(bymax, val)))
            draw.rectangle([cx + off - bwb * 0.45, min(y0b, yv), cx + off + bwb * 0.45, max(y0b, yv)], fill=col)
        yv5 = ymapB(b_v5[i]) + (11 * S if b_v5[i] < 0 else -11 * S)
        draw.text((cx + bwb, max(by0 + 10 * S, min(by1 - 10 * S, yv5))), f"{b_v5[i]:+.1f}", font=f_smb, fill=(10, 90, 65), anchor="mm")
        draw.text((cx, by1 + 20 * S), labels_b[i], font=f_sm, fill=C_TXT, anchor="mm")

    draw.text((bx0 + 5.5 * swb, by0 + 14 * S), "dup -30%", font=f_smb, fill=(10, 90, 65), anchor="mm")

    out = FIGS / "fig5_llm_cont2d.png"
    img.resize((W // S, H // S), Image.LANCZOS).save(out, dpi=(160, 160))
    return out


if __name__ == "__main__":
    p = render_llm_and_cont()
    print(f"Saved {p}")
