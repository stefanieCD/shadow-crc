# -*- coding: utf-8 -*-
"""
V5 Continuous-Space Core (`ContCoop2D-V5`):
Closed-Loop Continuous Shadow Team Rollout (with Depot Cold-Start Init + Exact-Arrival &
Post-Service Replanning) + Conformal-Modulated Single-Pass Swept-Disc Suppression
+ CUSUM Anti-Drift Defense + Downside-Protected Conformal Stability Score psi_v5.
"""
import math
import numpy as np

from .env2_continuous_coop import (
    WORLD_SIZE, V_MAX, R_SENSE, R_SERVICE, S_REQ, N_AGENTS,
    ANCHOR_ARR, _DISC_NEIGH, continuous_step, rollout_continuous,
    fast_continuous_utility, age_bin_cont,
)

# Precompute pairwise anchor distances & sensing masks for fast shadow replanning
_TWO_S2_CONT = 2.0 * (14.0 ** 2)
_D_ANCHOR = np.hypot(
    ANCHOR_ARR[:, None, 0] - ANCHOR_ARR[None, :, 0],
    ANCHOR_ARR[:, None, 1] - ANCHOR_ARR[None, :, 1],
)
_REP_LUT = 1.0 - np.exp(-(_D_ANCHOR * _D_ANCHOR) / _TWO_S2_CONT)


def age_bin_cont_v5(age: int) -> int:
    """5-bin age stratification separating moderate high-delay (14..18) from blackout tails (>18)."""
    if age <= 4:
        return 0
    elif age <= 8:
        return 1
    elif age <= 13:
        return 2
    elif age <= 18:
        return 3
    return 4


def compute_psi_v5_cont(u_pred, u_low, u_safe, idx_pred, idx_safe,
                        weights_list, ages_list, q_rad):
    """Exact continuous-space counterpart of V5 Downside-Protected Conformal Stability Score."""
    if int(idx_pred) == int(idx_safe):
        return 1.0
    vp = float(u_pred[idx_pred])
    vs_safe = float(u_safe[idx_safe])
    if vp <= 1e-12 or vs_safe <= 1e-12:
        return 0.0
    base_ratio = max(0.0, min(1.0, float(u_safe[idx_pred]) / (vs_safe + 1e-12)))
    retention = max(0.0, min(1.0, float(u_low[idx_pred]) / (vp + 1e-12)))
    mw = float(np.mean(weights_list)) if weights_list else 0.5
    mq = float(np.mean([float(q_rad.get(age_bin_cont_v5(int(a)), q_rad.get(str(age_bin_cont_v5(int(a))), 15.0)))
                        for a in ages_list])) if ages_list else 0.0
    w_tight = mw / (1.0 + mq / WORLD_SIZE)
    pred_adv = max(0.0, min(1.0, (vp - float(u_pred[idx_safe])) / (vp + 1e-12)))
    psi = 0.52 * base_ratio + 0.23 * retention + 0.15 * w_tight + 0.10 * pred_adv
    return max(0.0, min(0.995, psi))


class V5ContShadowEngine:
    """Closed-Loop Continuous Shadow Team Rollout + Anti-Replay + CUSUM Drift Defense."""

    def __init__(self, n_agents=N_AGENTS, use_cusum=True, anti_replay=True, damped=True):
        self.n_agents = n_agents
        self.use_cusum = use_cusum
        self.anti_replay = anti_replay
        self.damped = damped
        self.pos_cache = {k: {} for k in range(n_agents)}
        self.int_seg = {k: {} for k in range(n_agents)}
        self.align_hist = {k: {} for k in range(n_agents)}
        self.cusum_s = {k: {j: 0.0 for j in range(n_agents)} for k in range(n_agents)}

    def infer(self, k, now_t, vt, own_pos, own_goal,
              view_pos, view_int, view_pos_ts, view_int_ts,
              open_tasks, srv_prog, shared_belief, q_rad=None,
              sweep_strength=0.65, max_hor=16):
        M = len(ANCHOR_ARR)
        eff_pos, eff_st = {}, {}

        # 1. Monotonic anti-replay position cache
        for j, rp in view_pos.items():
            rt = int(view_pos_ts.get(j, 0))
            prev = self.pos_cache[k].get(j)
            if self.anti_replay and prev is not None and rt < prev[1]:
                eff_pos[j], eff_st[j] = prev[0], prev[1]
            else:
                self.pos_cache[k][j] = (rp, rt)
                eff_pos[j], eff_st[j] = rp, rt

        # 2. Monotonic anti-replay waypoint segment cache
        eff_int = {}
        for j, rg in view_int.items():
            if rg is None:
                continue
            it = int(view_int_ts.get(j, eff_st.get(j, 0)))
            segs = self.int_seg[k].setdefault(j, [])
            if self.anti_replay and segs and it < segs[-1][0]:
                eff_int[j] = segs[-1][1]
            else:
                if not segs or math.hypot(segs[-1][1][0] - rg[0], segs[-1][1][1] - rg[1]) > 0.5 or it > segs[-1][0]:
                    segs.append((it, (float(rg[0]), float(rg[1]))))
                    if len(segs) > 8:
                        del segs[:-8]
                eff_int[j] = (float(rg[0]), float(rg[1]))

        # 3. Depot Cold-Start Priority Inference for j < k when early waypoints haven't arrived yet
        inferred_int = dict(eff_int)
        if shared_belief is not None and self.damped and now_t >= 1:
            missing_hi = [j for j in range(k) if j not in inferred_int and j in eff_pos]
            if missing_hi:
                for j in range(k):
                    if j not in inferred_int and j in eff_pos:
                        mr = []
                        for i in range(j):
                            pt = inferred_int.get(i, eff_pos.get(i))
                            if pt is not None:
                                mr.append((pt[0], pt[1], 0.0))
                        sc_j, _, _ = fast_continuous_utility(shared_belief, eff_pos[j], mr, kappa_r=0.0)
                        bi = int(np.argmax(sc_j))
                        inferred_int[j] = (float(ANCHOR_ARR[bi, 0]), float(ANCHOR_ARR[bi, 1]))

        # 4. Kinematic-intent + Page's CUSUM drift + border-feasibility weights
        ages, weights = {}, {}
        spoofed = set()
        for j, sp in eff_pos.items():
            if j == k:
                ages[j] = 0
                weights[j] = 1.0
                continue
            st = eff_st[j]
            age = max(0, now_t - st)
            ages[j] = age
            g = eff_int.get(j, inferred_int.get(j))
            is_ann = (j in eff_int)
            if g is not None and age > 0:
                ah = self.align_hist[k].get(j)
                ema_err = ah["ema"] if ah else 0.0
                inst_pen = 0.0
                if is_ann and ah is not None and st > ah["st"]:
                    dt = max(1, st - ah["st"])
                    d_prev = math.hypot(ah["sp"][0] - ah["g"][0], ah["sp"][1] - ah["g"][1])
                    if dt * V_MAX <= max(V_MAX, d_prev - 2.8):
                        exp_pts = rollout_continuous(ah["sp"], ah["g"], dt)
                        exp_p = exp_pts[-1] if exp_pts else ah["sp"]
                        err_m = math.hypot(sp[0] - exp_p[0], sp[1] - exp_p[1])
                        norm_err = err_m / max(2.0, 0.55 * V_MAX * dt)
                        ema_err = 0.65 * norm_err + 0.35 * ema_err
                    else:
                        norm_err = 0.0
                        ema_err *= 0.85

                    if self.use_cusum:
                        mvx, mvy = sp[0] - ah["sp"][0], sp[1] - ah["sp"][1]
                        tnx, tny = g[0] - sp[0], g[1] - sp[1]
                        mvn, tnn = math.hypot(mvx, mvy), math.hypot(tnx, tny)
                        cos_s = (mvx * tnx + mvy * tny) / (mvn * tnn + 1e-9) if (mvn > 2.0 and tnn > 6.0) else 1.0
                        sw_flag = 1.0 if (math.hypot(ah["g"][0] - g[0], ah["g"][1] - g[1]) > 5.0 and dt * V_MAX + 4.0 < d_prev) else 0.0
                        inc = max(0.0, norm_err - 0.35) + 0.90 * max(0.0, 0.35 - cos_s) * sw_flag
                        self.cusum_s[k][j] = max(0.0, 0.82 * self.cusum_s[k][j] + inc - 0.12)

                is_known_tgt = bool(open_tasks and any(math.hypot(g[0] - tx, g[1] - ty) < 3.0 for tx, ty, _ in open_tasks.values()))
                if is_ann and (not is_known_tgt) and (g[0] < 3.5 or g[0] > 96.5 or g[1] < 3.5 or g[1] > 96.5) and math.hypot(g[0] - sp[0], g[1] - sp[1]) > 25.0:
                    inst_pen += 2.4

                if is_ann and (ah is None or st > ah["st"] or math.hypot(ah["g"][0] - g[0], ah["g"][1] - g[1]) > 1.0):
                    self.align_hist[k][j] = {"g": g, "sp": sp, "st": st, "ema": ema_err}

                if self.damped:
                    c_pen = (1.15 * self.cusum_s[k][j]) if self.use_cusum else 0.0
                    z = 1.90 - 0.62 * (ema_err + inst_pen + c_pen) - 0.038 * age
                    w = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
                    if not is_ann:
                        w *= 0.80
                    if inst_pen >= 2.0 or (self.use_cusum and self.cusum_s[k][j] >= 2.2):
                        spoofed.add(j)
                else:
                    w = 1.0
                weights[j] = w
            else:
                weights[j] = 0.35

        # 5. Closed-Loop Continuous Shadow Team Rollout (exact-arrival & post-service replan)
        supp_mult = np.ones(M, dtype=np.float64)
        active_mates = [j for j in range(self.n_agents) if j != k and j in eff_pos]
        if not active_mates or now_t == 0 or shared_belief is None:
            return (eff_pos, dict(eff_pos), dict(eff_pos), dict(inferred_int), dict(eff_int), supp_mult, ages, weights)

        min_st = min(eff_st[j] for j in active_mates)
        t_start = max(min_st, now_t - max_hor)

        x_sh = {k: own_pos}
        g_sh = {k: own_goal}
        for j in active_mates:
            st = eff_st[j]
            sp = eff_pos[j]
            segs = self.int_seg[k].get(j, [])
            g0 = eff_int.get(j, inferred_int.get(j))
            if segs and j in eff_int:
                older = [sg for sg in segs if sg[0] <= max(st, t_start)]
                g0 = older[-1][1] if older else segs[0][1]
            if j in spoofed:
                g0 = None
            if st < t_start and g0 is not None and weights[j] >= 0.30:
                pts = rollout_continuous(sp, g0, t_start - st)
                x_sh[j] = pts[-1] if pts else sp
            else:
                x_sh[j] = sp
            g_sh[j] = g0

        b_sh = shared_belief.copy()
        sh_tasks = dict(open_tasks) if open_tasks else {}
        sh_prog = dict(srv_prog) if srv_prog else {}
        sh_done = set()
        finished_srv = set()

        seg_by_j = {}
        for j in active_mates:
            seg_by_j[j] = {} if j in spoofed else {
                sw_t: ng for (sw_t, ng) in self.int_seg[k].get(j, []) if sw_t > t_start
            }

        swept_by_mate = {j: np.zeros(M, dtype=np.float64) for j in active_mates}
        sh_swept_by_mate = {j: np.zeros(M, dtype=bool) for j in active_mates}
        R_SENSE_SQ = R_SENSE * R_SENSE

        for tau in range(t_start, now_t):
            for j in active_mates:
                if eff_st[j] == tau:
                    x_sh[j] = eff_pos[j]
                if tau in seg_by_j[j]:
                    g_sh[j] = seg_by_j[j][tau]
                    finished_srv.discard(j)

            for j in active_mates:
                if eff_st[j] > tau or j in spoofed or weights[j] < 0.30:
                    continue
                cur_xy = x_sh[j]

                # Track shadow servicing on known targets
                serving_now = False
                if sh_tasks and g_sh[j] is not None:
                    for tid, (tx, ty, dl_t) in list(sh_tasks.items()):
                        if math.hypot(g_sh[j][0] - tx, g_sh[j][1] - ty) < 3.0:
                            if math.hypot(cur_xy[0] - tx, cur_xy[1] - ty) <= R_SERVICE:
                                sh_prog[tid] = sh_prog.get(tid, 0) + 1
                                serving_now = True
                                if sh_prog[tid] >= S_REQ:
                                    sh_done.add(tid)
                                    sh_tasks.pop(tid, None)
                                    g_sh[j] = None
                                    finished_srv.add(j)
                            break
                if serving_now:
                    continue

                if g_sh[j] is not None and open_tasks:
                    for tid in sh_done:
                        tx, ty, _ = open_tasks[tid]
                        if math.hypot(g_sh[j][0] - tx, g_sh[j][1] - ty) < 3.0:
                            g_sh[j] = None
                            finished_srv.add(j)
                            break

                # Replan ONLY on exact arrival (<= 2.8m, matching real planner) or post-service completion!
                is_srv_goal = bool(
                    g_sh[j] is not None and sh_tasks and any(
                        math.hypot(g_sh[j][0] - tx, g_sh[j][1] - ty) < 3.0 for tx, ty, _ in sh_tasks.values()
                    )
                )
                need_replan = (g_sh[j] is None and j in finished_srv) or (
                    g_sh[j] is not None and (not is_srv_goal) and
                    math.hypot(cur_xy[0] - g_sh[j][0], cur_xy[1] - g_sh[j][1]) <= 2.8
                )
                if need_replan:
                    mates_sh = []
                    for i in range(self.n_agents):
                        if i == j: continue
                        if i < j and g_sh.get(i) is not None:
                            mates_sh.append((g_sh[i][0], g_sh[i][1], 0.0))
                        elif i in x_sh:
                            mates_sh.append((x_sh[i][0], x_sh[i][1], 0.0))
                    sc, _, _ = fast_continuous_utility(b_sh, cur_xy, mates_sh, kappa_r=0.0)
                    best_i = int(np.argmax(sc))
                    g_sh[j] = (float(ANCHOR_ARR[best_i, 0]), float(ANCHOR_ARR[best_i, 1]))
                    finished_srv.discard(j)

            # Advance shadow teammates & record conformal-modulated post-vt swept corridor
            for j in active_mates:
                if eff_st[j] > tau or j in spoofed or weights[j] < 0.30 or g_sh[j] is None:
                    continue
                nxt_xy = continuous_step(x_sh[j], g_sh[j])
                x_sh[j] = nxt_xy
                steps_ahead = tau - eff_st[j] + 1
                decay = weights[j] * math.exp(-0.05 * max(0, steps_ahead - 3))
                if decay > 0.15 and sweep_strength > 0.0 and ages[j] > 3:
                    dx = ANCHOR_ARR[:, 0] - nxt_xy[0]
                    dy = ANCHOR_ARR[:, 1] - nxt_xy[1]
                    hit = (dx * dx + dy * dy) <= R_SENSE_SQ
                    new_hit = hit & (~sh_swept_by_mate[j])
                    if np.any(new_hit):
                        sh_swept_by_mate[j] |= new_hit
                        b_sh[new_hit] *= (1.0 - 0.65 * sweep_strength * decay)
                    if tau >= max(vt, eff_st[j] + 2):
                        swept_by_mate[j][hit] = np.maximum(swept_by_mate[j][hit], decay)

        # Combine independent per-teammate single-pass swept probabilities modulated by conformal tightness
        if sweep_strength > 0.0:
            not_cov = np.ones(M, dtype=np.float64)
            for j in active_mates:
                aj = ages.get(j, 0)
                if aj <= 3 or aj > 20:
                    continue
                s_j = swept_by_mate[j]
                if np.any(s_j > 0.0):
                    qj = float(q_rad.get(age_bin_cont_v5(aj), q_rad.get(str(age_bin_cont_v5(aj)), 18.0))) if q_rad else 18.0
                    c_mod = 1.0 / (1.0 + 0.025 * qj)
                    not_cov *= (1.0 - 0.78 * sweep_strength * c_mod * s_j)
            supp_mult = 1.0 - 0.52 * (1.0 - not_cov)

        pred_pos = {k: own_pos}
        pred_rep = {k: own_pos}
        act_int, safe_int = {}, {}
        for j in active_mates:
            sp = eff_pos[j]
            wj = weights[j]
            if j in spoofed or wj < 0.30:
                pred_pos[j] = sp
                pred_rep[j] = sp
                if j not in spoofed and j in eff_int:
                    safe_int[j] = eff_int[j]
            else:
                hx, hy = x_sh[j]
                pred_pos[j] = (sp[0] + wj * (hx - sp[0]), sp[1] + wj * (hy - sp[1]))
                r_frac = min(wj, 0.68)
                pred_rep[j] = sp if ages[j] <= 3 else (
                    sp[0] + r_frac * (hx - sp[0]),
                    sp[1] + r_frac * (hy - sp[1]),
                )
                if g_sh.get(j) is not None:
                    act_int[j] = g_sh[j]
                if j in eff_int:
                    safe_int[j] = eff_int[j]
                elif j in inferred_int:
                    safe_int[j] = inferred_int[j]

        return eff_pos, pred_pos, pred_rep, act_int, safe_int, supp_mult, ages, weights
