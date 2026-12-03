# -*- coding: utf-8 -*-
"""Generate HERACLES-style Fig. 1 (Empirical Motivation) and Fig. 2 (SHADOW-CRC Architecture)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figs"
OUT.mkdir(parents=True, exist_ok=True)

def _font_file(candidates):
    for cand in candidates:
        if Path(cand).is_file():
            return cand
    return candidates[-1]

REG = _font_file([
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
])
BOLD = _font_file([
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
])


def font(sz, bold=False):
    try:
        return ImageFont.truetype(BOLD if bold else REG, sz)
    except Exception:
        return ImageFont.load_default()


def arrow(draw, p0, p1, color=(50, 60, 72), width=4, head=14):
    x0, y0 = p0; x1, y1 = p1
    draw.line([p0, p1], fill=color, width=width)
    dx, dy = x1 - x0, y1 - y0
    d = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / d, dy / d
    px, py = -uy, ux
    tip = (x1, y1)
    l = (x1 - head * ux + 0.52 * head * px, y1 - head * uy + 0.52 * head * py)
    r = (x1 - head * ux - 0.52 * head * px, y1 - head * uy - 0.52 * head * py)
    draw.polygon([tip, l, r], fill=color)


def rbox(draw, xy, fill, outline, radius=14, width=3):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def render_fig1_motivation():
    S = 2
    W, H = 1360 * S, 430 * S
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    ft = font(14 * S, True)
    fl = font(10.5 * S, True)
    fs = font(9.5 * S, False)
    fsb = font(9.5 * S, True)
    C_TXT = (30, 38, 46)
    C_MUT = (105, 115, 125)
    C_GRID = (228, 232, 236)

    # --- Panel (a): Why existing open-loop methods degrade Cooperative Search (960 locked eps) ---
    ax0, ax1, ay0, ay1 = 78 * S, 675 * S, 55 * S, 360 * S
    draw.text(((ax0 + ax1) / 2, 25 * S), "(a) Cooperative SEARCH Failure of Open-Loop Methods (960 Locked Eps)",
              font=ft, fill=C_TXT, anchor="mm")

    names = ["CV\nAlways", "V4 Open\nLoop", "CoDe\nInspired", "Naive\nUnguard", "Sender\nDR", "SHADOW\n-CRC", "Oracle\nCeiling"]
    vals = [9.78, 2.02, 1.92, 1.46, -0.19, -2.18, -12.92]
    cols = [(215, 78, 65), (242, 130, 90), (235, 165, 95), (225, 185, 110), (150, 168, 195), (27, 158, 119), (95, 105, 115)]

    ymin, ymax = -15.0, 12.0
    def ym(v): return ay1 - (v - ymin) / (ymax - ymin) * (ay1 - ay0)
    for yt in [-15, -10, -5, 0, 5, 10]:
        yy = ym(yt)
        draw.line([(ax0, yy), (ax1, yy)], fill=(60, 66, 74) if yt == 0 else C_GRID, width=2 * S if yt == 0 else 1 * S)
        draw.text((ax0 - 8 * S, yy), f"{yt:+d}" if yt != 0 else "0", font=fs, fill=C_MUT, anchor="rm")
    draw.rectangle([ax0, ay0, ax1, ay1], outline=(155, 162, 168), width=1 * S)
    draw.text((14 * S, (ay0 + ay1) / 2), "dT vs Std\n(slots)", font=fl, fill=C_TXT, anchor="lm")

    sw = (ax1 - ax0) / len(names)
    y0 = ym(0.0)
    for i, (nm, val, col) in enumerate(zip(names, vals, cols)):
        cx = ax0 + (i + 0.5) * sw
        yv = ym(val)
        draw.rectangle([cx - sw * 0.30, min(y0, yv), cx + sw * 0.30, max(y0, yv)], fill=col)
        yl = yv - 11 * S if val >= 0 else yv + 12 * S
        draw.text((cx, max(ay0 + 12 * S, min(ay1 - 12 * S, yl))), f"{val:+.2f}", font=fsb,
                  fill=(180, 35, 30) if val > 0 else ((12, 95, 68) if i == 5 else C_TXT), anchor="mm")
        draw.text((cx, ay1 + 20 * S), nm, font=fs, fill=C_TXT, anchor="mm")
    draw.text((ax0 + 1.9 * sw, ay0 + 16 * S), "Worse than stale GOSC (>0)", font=fsb, fill=(185, 40, 35), anchor="mm")

    # --- Panel (b): Prediction-Adoption Paradox & LLM Token-Speedup Trade-off ---
    bx0, bx1, by0, by1 = 755 * S, 1335 * S, 55 * S, 360 * S
    draw.text(((bx0 + bx1) / 2, 25 * S), "(b) Risk Violation & LLM Context Overhead Motivating SHADOW-CRC",
              font=ft, fill=C_TXT, anchor="mm")

    # Draw 3 clear metric comparison cards inside Panel (b)
    draw.rectangle([bx0, by0, bx1, by1], fill=(249, 251, 253), outline=(185, 194, 204), width=1 * S)

    cards = [
        ("Harmful Decision-Flip Risk (20 Locked Scen.)",
         [("V5 NoGate (Unguarded)", 13.4, (220, 62, 55), "0/20 <= 5%"),
          ("V4 Open-Loop CRC", 4.3, (242, 138, 92), "18/20 <= 5% (fails tamper)"),
          ("SHADOW-CRC (Ours)", 3.9, (27, 158, 119), "20/20 <= 5% & 20/20 cov>=90%")],
         16.0, "%", 5.0),
        ("Frozen-LLM Prompt Token Overhead (3 Models, n=72)",
         [("Concise 1-Line Append", 15.2, (141, 160, 203), "dT=-5.29 (n.s., sv -1.0%)"),
          ("V4 In-Place Compact", 0.0, (242, 138, 92), "dT=-3.88 (n.s.)"),
          ("SHADOW-CRC In-Place", -0.1, (27, 158, 119), "dT=-12.94 (p=0.0032)")],
         20.0, "%", None),
    ]
    cy = by0 + 14 * S
    for title, items, vmax, unit, limit_v in cards:
        ch = 136 * S
        rbox(draw, [bx0 + 12 * S, cy, bx1 - 12 * S, cy + ch], fill="white", outline=(210, 218, 226), radius=10, width=2)
        draw.text((bx0 + 24 * S, cy + 16 * S), title, font=fl, fill=C_TXT, anchor="lm")
        bar_x0, bar_x1 = bx0 + 195 * S, bx0 + 380 * S
        if limit_v is not None:
            lx = bar_x0 + (limit_v / vmax) * (bar_x1 - bar_x0)
            draw.line([(lx, cy + 30 * S), (lx, cy + ch - 10 * S)], fill=(200, 35, 50), width=2 * S)
            draw.text((lx + 4 * S, cy + 34 * S), "5% limit", font=font(8.5 * S, True), fill=(200, 35, 50), anchor="lm")
        ry = cy + 48 * S
        for lbl, val, col, note in items:
            draw.text((bx0 + 24 * S, ry), lbl, font=fsb, fill=C_TXT, anchor="lm")
            bw = max(6 * S, (max(0.0, val) / vmax) * (bar_x1 - bar_x0))
            draw.rectangle([bar_x0, ry - 9 * S, bar_x0 + bw, ry + 9 * S], fill=col)
            tx_pos = max(bar_x0 + bw + 8 * S, (lx + 6 * S) if (limit_v is not None and val <= limit_v) else 0)
            draw.text((tx_pos, ry), f"{val:+.1f}{unit} | {note}" if unit == "%" and val <= 0 else f"{val:.1f}{unit} | {note}",
                      font=fsb, fill=col if col == (27, 158, 119) else C_TXT, anchor="lm")
            ry += 29 * S
        cy += ch + 14 * S

    p = OUT / "fig1_motivation.png"
    img.resize((W // S, H // S), Image.LANCZOS).save(p, dpi=(180, 180))
    return p


def render_fig2_architecture():
    S = 2
    W, H = 1420 * S, 540 * S
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)

    fH = font(14 * S, True)
    fM = font(11.5 * S, True)
    fB = font(10 * S, False)
    fBb = font(10 * S, True)
    fSm = font(9 * S, False)

    # Top title banner
    draw.text((W / 2, 22 * S), "SHADOW-CRC: Receiver-Side Conformal Shadow-Rollout Defense Architecture (Zero Sender Modification)",
              font=fH, fill=(24, 34, 46), anchor="mm")

    # Outer receiver boundary
    rbox(draw, [315 * S, 48 * S, 1395 * S, 518 * S], fill=(247, 250, 253), outline=(45, 98, 158), radius=18, width=4)
    draw.text((335 * S, 66 * S), "Receiver Agent k (Local Causal Execution — 1.35 to 1.61 ms/agent/slot; 0 Extra Wireless Bits)",
              font=fM, fill=(32, 78, 132), anchor="lm")

    # Left Block: Unmodified Edge & Adversarial Channel
    rbox(draw, [22 * S, 78 * S, 278 * S, 255 * S], fill=(242, 245, 249), outline=(110, 122, 138), radius=14, width=3)
    draw.text((150 * S, 98 * S), "Unmodified Edge & Senders", font=fM, fill=(35, 45, 58), anchor="mm")
    for idx, line in enumerate([
        "• Standard GOSC / ContCoop2D",
        "• Common Belief Snapshot L_c(v_t)",
        "• Team Positions {x_j(s_j), s_j}",
        "• Team Intentions {g_j(t_j), t_j}",
        "• ZERO Protocol / Weight Changes",
    ]):
        draw.text((36 * S, 126 * S + idx * 24 * S), line, font=fB, fill=(45, 55, 68), anchor="lm")

    rbox(draw, [22 * S, 295 * S, 278 * S, 500 * S], fill=(254, 242, 242), outline=(202, 58, 52), radius=14, width=3)
    draw.text((150 * S, 316 * S), "Adversarial Wireless Link", font=fM, fill=(175, 34, 30), anchor="mm")
    for idx, line in enumerate([
        "• Broadcast Delay d & Loss l",
        "• Packet Replay (Old Snapshots)",
        "• Periodic Burst Blackouts",
        "• Asymmetric Selective Delay",
        "• Intent Spoofing / Drift (35-55%)",
        "  => Stale AoI Delta_j = u - s_j",
    ]):
        draw.text((36 * S, 344 * S + idx * 24 * S), line, font=fB, fill=(130, 32, 30), anchor="lm")

    arrow(draw, (150 * S, 255 * S), (150 * S, 293 * S), color=(185, 50, 45), width=4, head=14)
    arrow(draw, (278 * S, 380 * S), (336 * S, 230 * S), color=(185, 50, 45), width=4, head=14)

    # Module I Box (Top-Center)
    rbox(draw, [340 * S, 88 * S, 835 * S, 315 * S], fill=(235, 247, 242), outline=(24, 138, 102), radius=14, width=3)
    draw.text((587 * S, 108 * S), "Module I: Anti-Tamper Closed-Loop Shadow Rollout", font=fM, fill=(16, 102, 74), anchor="mm")
    sub1 = [
        ("1. Monotonic Anti-Replay Cache", "Reject stale overwrites: keep max(s_j), ordered segments"),
        ("2. Kinematic / CUSUM + Boundary Guard", "EMA & Page's CUSUM + border footprint -> isolate spoofed j"),
        ("3. Closed-Loop Shadow Team Rollout", "Replay j!=k on L_c: hysteresis peel-off + post-service replan"),
        ("4. Split-Conformal Reachability", "Age-stratified 90% balls R_j(u) = B(x_hat_j, q_0.9(Delta_j))"),
    ]
    sy = 132 * S
    for h, desc in sub1:
        rbox(draw, [356 * S, sy, 819 * S, sy + 39 * S], fill="white", outline=(140, 202, 180), radius=8, width=2)
        draw.text((368 * S, sy + 12 * S), h, font=fBb, fill=(16, 98, 70), anchor="lm")
        draw.text((368 * S, sy + 28 * S), desc, font=fSm, fill=(55, 65, 72), anchor="lm")
        sy += 44 * S

    # Module II Box (Bottom-Center)
    rbox(draw, [340 * S, 338 * S, 835 * S, 502 * S], fill=(238, 244, 254), outline=(46, 104, 188), radius=14, width=3)
    draw.text((587 * S, 358 * S), "Module II: Downside-Protected Conformal Risk Gate", font=fM, fill=(30, 74, 145), anchor="mm")
    sub2 = [
        ("Downside-Protected Score psi_v5(u) in [0, 1]",
         "0.52*BaseRatio(U_safe) + 0.23*Retention(U_low) + 0.15*w*Tight + 0.10*Adv"),
        ("Seed-Level 1D CRC / Online AoI-WCRC Gate",
         "Calibrated on independent missions (n_cal=150): E[L_test(lam)] <= alpha=0.05"),
        ("Safe Decision Switch:  adopt = I[psi_v5(u) >= lam_hat]",
         "Pass -> adopt shadow state | Reject -> seamless fallback to (U_safe, eff_pos)"),
    ]
    sy = 378 * S
    for h, desc in sub2:
        rbox(draw, [356 * S, sy, 819 * S, sy + 36 * S], fill="white", outline=(146, 180, 232), radius=8, width=2)
        draw.text((368 * S, sy + 11 * S), h, font=fBb, fill=(28, 72, 142), anchor="lm")
        draw.text((368 * S, sy + 26 * S), desc, font=fSm, fill=(55, 65, 72), anchor="lm")
        sy += 40 * S

    # Module III Box (Right)
    rbox(draw, [880 * S, 88 * S, 1375 * S, 502 * S], fill=(254, 247, 235), outline=(212, 126, 36), radius=14, width=3)
    draw.text((1127 * S, 108 * S), "Module III: Cooperative Execution & LLM Interface", font=fM, fill=(166, 88, 12), anchor="mm")

    rbox(draw, [898 * S, 130 * S, 1357 * S, 236 * S], fill="white", outline=(232, 178, 112), radius=10, width=2)
    draw.text((912 * S, 148 * S), "A. Bayesian En-Route LLR / Swept-Disc Suppression", font=fBb, fill=(158, 82, 10), anchor="lm")
    for idx, line in enumerate([
        "• Accumulates negative LLR L_delta_neg along shadow paths",
        "• Protected by no_hit_mask (never erases positive detections)",
        "• Prevents redundant corridor sweeping under large AoI",
    ]):
        draw.text((912 * S, 170 * S + idx * 20 * S), line, font=fSm, fill=(55, 62, 70), anchor="lm")

    rbox(draw, [898 * S, 252 * S, 1357 * S, 366 * S], fill="white", outline=(232, 178, 112), radius=10, width=2)
    draw.text((912 * S, 270 * S), "B. Zero-Token In-Place Compact Slot LLM Interface", font=fBb, fill=(158, 82, 10), anchor="lm")
    for idx, line in enumerate([
        "• Replaces candidate mass & teammate slots in-place if adopt=1",
        "• No text/JSON appending => -0.1% prompt token overhead",
        "• Blocks untrusted free-text injection; works on 4B-14B LLMs",
        "• Planner agents directly execute argmax(U_pred) or argmax(U_safe)",
    ]):
        draw.text((912 * S, 291 * S + idx * 18 * S), line, font=fSm, fill=(55, 62, 70), anchor="lm")

    rbox(draw, [898 * S, 382 * S, 1357 * S, 486 * S], fill="white", outline=(232, 178, 112), radius=10, width=2)
    draw.text((912 * S, 400 * S), "C. Capacity-Aware Full-Task Rescue Deconfliction", font=fBb, fill=(158, 82, 10), anchor="lm")
    for idx, line in enumerate([
        "• Single-capacity 1-to-1 matching on full sim.known_tasks",
        "• Decoupled from search-grid fallback (self-guarded via w_j>=0.4)",
        "• Eliminates multi-survivor blocking & preserves saved fraction",
    ]):
        draw.text((912 * S, 422 * S + idx * 20 * S), line, font=fSm, fill=(55, 62, 70), anchor="lm")

    # Arrows connecting M1 -> M2, M1 -> M3, M2 -> M3
    arrow(draw, (587 * S, 315 * S), (587 * S, 336 * S), color=(35, 95, 135), width=4, head=13)
    arrow(draw, (835 * S, 185 * S), (878 * S, 185 * S), color=(24, 138, 102), width=4, head=13)
    arrow(draw, (835 * S, 420 * S), (878 * S, 320 * S), color=(46, 104, 188), width=4, head=13)
    arrow(draw, (835 * S, 260 * S), (878 * S, 430 * S), color=(24, 138, 102), width=3, head=12)

    p = OUT / "fig2_architecture.png"
    img.resize((W // S, H // S), Image.LANCZOS).save(p, dpi=(180, 180))
    return p


if __name__ == "__main__":
    print(render_fig1_motivation())
    print(render_fig2_architecture())
