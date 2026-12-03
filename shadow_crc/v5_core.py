# -*- coding: utf-8 -*-
"""
V5 Frozen Final Core (Receiver-Side Conformal Shadow Rollout Defense for GOSC)

Frozen Architecture (frozen strictly on DEV seeds 6800..6963, zero locked-seed leakage):
  - Module 1: Common-Knowledge Closed-Loop Shadow Team Rollout + Anti-Replay State/Intent Cache
              + Kinematic-Intent & Map-Boundary Feasibility Consistency + Age-Stratified Split
              Conformal Reachable Radii (alpha_cov = 0.10). Includes hysteresis peel-off and
              post-rescue shadow replanning so completed rescue teammates resume searching.
  - Module 2: Downside-Protected Conformal Stability Score psi_v5(u) in [0, 1] + Exact
              Finite-Sample Seed-Level 1D Conformal Risk Control (CRC, alpha = 0.05, grid=201).
  - Module 3: Bayesian En-Route LLR Suppression (no-hit mask protected, adaptive sweep_strength
              = 0.48 for severe search delay dl >= 15 and 0.65 otherwise) + Capacity-Aware
              Conformal-Guarded Rescue Task Deconfliction on full known tasks.
"""
import math
import numpy as np

from gosc.belief import sigmoid, box_sum
from gosc.rescue import rescue_choice
from .v4_core import (
    _get_grid_luts,
    step_toward,
    sigmoid_scalar,
    conformal_reachable_radius,
)


def _step_one(pos, target_xy):
    x, y = int(pos[0]), int(pos[1])
    tx, ty = int(target_xy[0]), int(target_xy[1])
    dx, dy = tx - x, ty - y
    if abs(dx) >= abs(dy) and dx != 0:
        x += 1 if dx > 0 else -1
    elif dy != 0:
        y += 1 if dy > 0 else -1
    return (x, y)


def pick_v5_sweep(task: str, dl: int):
    """Causal receiver-side sweep schedule (only uses task and nominal delay)."""
    if task == "search" and int(dl) >= 15:
        return 0.48, 1.8
    return 0.65, 2.2


def compute_decision_confidence_v5(u_pred, u_pred_low, u_safe, tgt_pred, tgt_safe,
                                   weights_list, ages_list, q_radii, cfg):
    """
    V5 Downside-Protected Conformal Stability Score psi_v5(u) in [0, 1]:
      - Zero switching risk when tgt_pred == tgt_safe => psi = 1.0.
      - When tgt_pred != tgt_safe, combines:
          (1) Downside preservation under conservative U_safe
          (2) Conformal worst-case utility retention over 90% reachable balls R_{-k}(u)
          (3) Teammate trajectory consistency * conformal radius tightness
          (4) Predicted utility advantage over conservative choice
    100% causal (uses ONLY local legal inputs) -> exact finite-sample CRC validity.
    """
    if int(tgt_pred) == int(tgt_safe):
        return 1.0

    n = cfg.grid
    flat_p = u_pred.reshape(-1)
    flat_s = u_safe.reshape(-1)
    v_pred = float(flat_p[tgt_pred])
    v_safe_at_safe = float(flat_s[tgt_safe])
    if v_pred <= 1e-12 or v_safe_at_safe <= 1e-12:
        return 0.0

    v_safe_at_pred = float(flat_s[tgt_pred])
    base_ratio = max(0.0, min(1.0, v_safe_at_pred / (v_safe_at_safe + 1e-12)))

    v_low = float(u_pred_low.reshape(-1)[tgt_pred])
    retention = max(0.0, min(1.0, v_low / (v_pred + 1e-12)))

    mean_w = float(np.mean(weights_list)) if weights_list else 0.5
    mean_q = float(np.mean([conformal_reachable_radius(int(a), q_radii) for a in ages_list])) if ages_list else 0.0
    tightness = 1.0 / (1.0 + mean_q / float(n))
    w_tight = mean_w * tightness

    v_pred_at_safe = float(flat_p[tgt_safe])
    pred_adv = max(0.0, min(1.0, (v_pred - v_pred_at_safe) / (v_pred + 1e-12)))

    psi = 0.52 * base_ratio + 0.23 * retention + 0.15 * w_tight + 0.10 * pred_adv
    return max(0.0, min(0.995, psi))


class V5ShadowEngine:
    """Frozen V5 Causal Shadow Team Rollout + Anti-Replay + Consistency Engine."""

    def __init__(self, n_agents: int, grid: int, gamma0=1.85, gamma1=0.58, gamma2=0.032):
        self.n_agents = n_agents
        self.grid = grid
        self.gamma0 = gamma0
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.state_cache = {k: {} for k in range(n_agents)}
        self.intent_seg = {k: {} for k in range(n_agents)}
        self.align_hist = {k: {} for k in range(n_agents)}

    def infer(self, cfg, sim_sensor, vw, now_t, k, vt, own_pos, own_target,
              pos_ts_map, intent_ts_map, open_rescue_tasks=None, rescue_progress_snap=None,
              anti_replay=True, damped=True,
              hysteresis_peel=True, sweep_strength=0.65, sweep_cap=2.2,
              sweep_from_st=True, max_hor=20):
        n = cfg.grid
        r = cfg.sense_radius
        eff_pos, eff_s_t = {}, {}

        # 1. Anti-replay position alignment
        for j, raw_pos in vw.team_pos.items():
            raw_t = int(pos_ts_map.get(j, 0))
            prev = self.state_cache[k].get(j)
            if anti_replay and prev is not None and raw_t < prev[1]:
                eff_pos[j], eff_s_t[j] = prev[0], prev[1]
            else:
                self.state_cache[k][j] = (raw_pos, raw_t)
                eff_pos[j], eff_s_t[j] = raw_pos, raw_t

        # 2. Anti-replay intent history alignment
        eff_intents, eff_i_t = {}, {}
        for j, g_cell in vw.team_intent.items():
            it_t = int(intent_ts_map.get(j, eff_s_t.get(j, 0))) if intent_ts_map else eff_s_t.get(j, 0)
            segs = self.intent_seg[k].setdefault(j, [])
            if anti_replay and segs and it_t < segs[-1][0]:
                eff_intents[j] = segs[-1][1]
                eff_i_t[j] = segs[-1][0]
            else:
                if not segs or segs[-1][1] != g_cell or it_t > segs[-1][0]:
                    segs.append((it_t, int(g_cell)))
                    if len(segs) > 8:
                        del segs[:-8]
                eff_intents[j] = int(g_cell)
                eff_i_t[j] = it_t

        # 3. Kinematic-intent & map-boundary consistency weights
        ages = {}
        weights = {}
        spoofed = set()
        for j, s_pos in eff_pos.items():
            if j == k:
                ages[j] = 0
                weights[j] = 1.0
                continue
            s_t = eff_s_t[j]
            age = max(0, now_t - s_t)
            ages[j] = age
            g_use = eff_intents.get(j)
            if g_use is not None and age > 0:
                ah = self.align_hist[k].get(j)
                ema_err = ah["ema_err"] if ah is not None else 0.0
                g_xy_now = divmod(g_use, n)
                inst_pen = 0.0
                if ah is not None and s_t > ah["s_t"]:
                    prev_g_xy = divmod(ah["g"], n)
                    dt_obs = max(1, s_t - ah["s_t"])
                    d_prev_rem = abs(ah["s_pos"][0] - prev_g_xy[0]) + abs(ah["s_pos"][1] - prev_g_xy[1])
                    if dt_obs <= max(1, d_prev_rem - r):
                        exp_s = step_toward(ah["s_pos"], prev_g_xy, dt_obs)
                        step_err = abs(s_pos[0] - exp_s[0]) + abs(s_pos[1] - exp_s[1])
                        norm_err = step_err / max(1.0, 0.50 * dt_obs)
                        ema_err = 0.65 * norm_err + 0.35 * ema_err
                    else:
                        ema_err *= 0.85
                    mv_x, mv_y = s_pos[0] - ah["s_pos"][0], s_pos[1] - ah["s_pos"][1]
                    to_new_x, to_new_y = g_xy_now[0] - s_pos[0], g_xy_now[1] - s_pos[1]
                    if ah["g"] != g_use and dt_obs < d_prev_rem and (abs(mv_x) + abs(mv_y) >= 2):
                        if (mv_x * to_new_x + mv_y * to_new_y) < -4 and (abs(to_new_x) + abs(to_new_y) >= 18):
                            inst_pen += 2.2
                fx0, fx1 = max(0, g_xy_now[0] - r), min(n, g_xy_now[0] + r + 1)
                fy0, fy1 = max(0, g_xy_now[1] - r), min(n, g_xy_now[1] + r + 1)
                fp_ratio = float((fx1 - fx0) * (fy1 - fy0)) / float((2 * r + 1) ** 2)
                if fp_ratio < 0.50 and (abs(g_xy_now[0] - s_pos[0]) + abs(g_xy_now[1] - s_pos[1]) >= 10):
                    if not (open_rescue_tasks and g_use in open_rescue_tasks):
                        inst_pen += 2.6

                if ah is None or s_t > ah["s_t"] or ah["g"] != g_use:
                    self.align_hist[k][j] = {"g": g_use, "s_pos": s_pos, "s_t": s_t, "ema_err": ema_err}

                if damped:
                    eff_err = ema_err + inst_pen
                    w_j = sigmoid_scalar(self.gamma0 - self.gamma1 * eff_err - self.gamma2 * age)
                    if inst_pen >= 2.0 or ema_err >= 2.4:
                        spoofed.add(j)
                else:
                    w_j = 1.0
                weights[j] = w_j
            else:
                weights[j] = 0.50 if age == 0 else 0.35

        # 4. Closed-Loop Common-Knowledge Shadow Team Rollout
        dist_disc, rep_by_r = _get_grid_luts(n, cfg.distance_discount, cfg.repulsion_sigma)
        rep0 = rep_by_r[0]
        prior_llr = math.log((cfg.n_victims / float(n * n)) / (1.0 - cfg.n_victims / float(n * n)))
        no_hit_mask = (vw.Lc <= prior_llr + 0.30) & (~vw.declared.reshape(n, n))

        L_sh = vw.Lc.copy()
        L_delta_neg = np.zeros((n, n), dtype=np.float64)
        box_sh_cache = None

        active_mates = [j for j in range(cfg.n_agents) if j != k and j in eff_pos]
        if not active_mates or now_t == 0:
            return (eff_pos, dict(eff_pos), dict(eff_pos), dict(eff_intents),
                    dict(eff_intents), L_delta_neg, ages, weights, set())

        min_st = min(eff_s_t[j] for j in active_mates)
        t_start = max(min_st, now_t - max_hor)

        x_sh = {}
        g_sh = {}
        for j in range(cfg.n_agents):
            if j == k:
                x_sh[j] = own_pos
                g_sh[j] = own_target
                continue
            if j not in eff_pos:
                continue
            s_t = eff_s_t[j]
            s_pos = eff_pos[j]
            segs = self.intent_seg[k].get(j, [])
            g0 = eff_intents.get(j)
            if segs:
                older = [sg for sg in segs if sg[0] <= max(s_t, t_start)]
                g0 = older[-1][1] if older else segs[0][1]
            if j in spoofed:
                g0 = None
            if s_t < t_start and g0 is not None and weights[j] >= 0.30:
                x_sh[j] = step_toward(s_pos, divmod(g0, n), t_start - s_t)
            else:
                x_sh[j] = s_pos
            g_sh[j] = g0

        sh_tasks = dict(open_rescue_tasks) if open_rescue_tasks else {}
        sh_prog = dict(rescue_progress_snap) if rescue_progress_snap else {}
        shadow_done = set()
        finished_rescue = set()

        seg_by_j = {}
        for j in active_mates:
            seg_by_j[j] = {} if j in spoofed else {
                sw_t: ng for (sw_t, ng) in self.intent_seg[k].get(j, []) if sw_t > t_start
            }

        for tau in range(t_start, now_t):
            for j in active_mates:
                if eff_s_t[j] == tau:
                    x_sh[j] = eff_pos[j]
                if tau in seg_by_j[j]:
                    g_sh[j] = seg_by_j[j][tau]
                    finished_rescue.discard(j)

            for j in active_mates:
                if eff_s_t[j] > tau or j in spoofed or weights[j] < 0.30:
                    continue
                cur_xy = x_sh[j]
                cur_cell = cur_xy[0] * n + cur_xy[1]

                if cfg.task == "rescue" and sh_tasks:
                    if g_sh[j] in sh_tasks and g_sh[j] == cur_cell:
                        sh_prog[cur_cell] = sh_prog.get(cur_cell, 0) + 1
                        if sh_prog[cur_cell] >= cfg.rescue_service:
                            shadow_done.add(cur_cell)
                            sh_tasks.pop(cur_cell, None)
                            g_sh[j] = None
                            finished_rescue.add(j)
                        continue
                    if g_sh[j] in shadow_done:
                        g_sh[j] = None
                        finished_rescue.add(j)

                check_replan = False
                if g_sh[j] is None and j in finished_rescue:
                    check_replan = True
                elif g_sh[j] is not None:
                    if g_sh[j] == cur_cell:
                        check_replan = True
                    elif hysteresis_peel and not (cfg.task == "rescue" and g_sh[j] in sh_tasks):
                        gx, gy = divmod(g_sh[j], n)
                        if max(abs(cur_xy[0] - gx), abs(cur_xy[1] - gy)) <= r:
                            check_replan = True

                if check_replan:
                    if box_sh_cache is None:
                        p_sh_cache = sigmoid(L_sh)
                        p_sh_cache.reshape(-1)[vw.declared] = 0.0
                        box_sh_cache = box_sum(p_sh_cache, r)
                    sc = box_sh_cache * dist_disc[cur_xy[0], cur_xy[1]]
                    for i in range(cfg.n_agents):
                        if i == j: continue
                        if i < j and g_sh.get(i) is not None:
                            ox, oy = divmod(g_sh[i], n)
                        elif i in x_sh:
                            ox, oy = x_sh[i]
                        else:
                            continue
                        sc = sc * rep0[ox, oy]
                    flat_sc = sc.reshape(-1)
                    best_c = int(np.argmax(flat_sc))
                    if g_sh[j] is None or g_sh[j] == cur_cell or flat_sc[best_c] > cfg.hysteresis * flat_sc[g_sh[j]]:
                        g_sh[j] = best_c
                        finished_rescue.discard(j)

                if cfg.task == "rescue" and sh_tasks and tau >= vt:
                    s_pick = rescue_choice(
                        cfg, j, cur_xy, tau, sh_tasks,
                        {ii: gg for ii, gg in g_sh.items() if gg is not None},
                        g_sh[j], sh_prog, x_sh
                    )
                    if s_pick is not None:
                        g_sh[j] = s_pick
                        finished_rescue.discard(j)

            moved_any_sweep = False
            for j in active_mates:
                if eff_s_t[j] > tau or j in spoofed or weights[j] < 0.30 or g_sh[j] is None:
                    continue
                cur_xy = x_sh[j]
                gx, gy = divmod(g_sh[j], n)
                nxt_xy = _step_one(cur_xy, (gx, gy))
                x_sh[j] = nxt_xy

                steps_ahead = tau - eff_s_t[j] + 1
                decay = weights[j] * math.exp(-0.045 * max(0, steps_ahead - 4))
                if decay > 0.15 and sweep_strength > 0.0:
                    px, py = nxt_xy
                    x0, x1 = max(0, px - r), min(n, px + r + 1)
                    y0, y1 = max(0, py - r), min(n, py + r + 1)
                    sub_mask = no_hit_mask[x0:x1, y0:y1]
                    dl_sh = sweep_strength * decay * sim_sensor.llr_neg
                    L_sh[x0:x1, y0:y1][sub_mask] += dl_sh
                    moved_any_sweep = True
                    if tau >= vt or (sweep_from_st and tau > eff_s_t[j]):
                        L_delta_neg[x0:x1, y0:y1][sub_mask] += dl_sh

            if moved_any_sweep:
                box_sh_cache = None

        if sweep_cap > 0.0:
            L_delta_neg = np.maximum(L_delta_neg, sweep_cap * sim_sensor.llr_neg)

        pred_pos = {k: own_pos}
        pred_rep = {k: own_pos}
        pred_int = {}
        safe_int = {}
        for j in active_mates:
            s_pos = eff_pos[j]
            w_j = weights[j]
            if j in spoofed or w_j < 0.30:
                pred_pos[j] = s_pos
                pred_rep[j] = s_pos
                if j not in spoofed and j in eff_intents:
                    safe_int[j] = eff_intents[j]
            else:
                sx, sy = s_pos
                hx, hy = x_sh[j]
                if w_j >= 0.55:
                    pred_pos[j] = (hx, hy)
                else:
                    pred_pos[j] = (int(round(sx + w_j * (hx - sx))), int(round(sy + w_j * (hy - sy))))
                pred_rep[j] = s_pos
                if g_sh.get(j) is not None:
                    pred_int[j] = g_sh[j]
                if j in eff_intents:
                    safe_int[j] = eff_intents[j]

        return eff_pos, pred_pos, pred_rep, pred_int, safe_int, L_delta_neg, ages, weights, shadow_done
