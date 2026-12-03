# -*- coding: utf-8 -*-
"""
CCF-A Stage 3 — Second Heterogeneous Multi-Agent Benchmark:
Continuous-Space 2D Obstacle-Constrained Cooperative Patrol & Deadline Servicing (`ContCoop2D`)

Key Differences from Benchmark 1 (Discrete 2D Grid GOSC):
  1) Continuous Euclidean State & Action Space: Omega = [0, 100.0]^2 in R^2 (meters),
     continuous velocity ||v_k(t)||_2 <= v_max = 3.5 m/s, continuous obstacle-avoidance kinematics
     around 3 circular no-fly zones O_1, O_2, O_3!
  2) Continuous L2 Split-Conformal Reachability:
     R_j(u) = B_2(x_j^eff, v_max * Delta_j) cap B_2(x_hat_j(u), q_{1-alpha_cov}(Delta_j)) in R^2!
  3) Supports BOTH Continuous Potential-Field Planners (6 agents, n_cal=100, n_test=120 locked seeds)
     AND Heterogeneous Frozen-LLM Teams (4 Frozen LLMs + 2 Continuous Controllers, n_test=20 locked seeds)!
"""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import concurrent.futures, hashlib, json, math, re, ssl, string, threading, time, urllib.error, urllib.request
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np

WORLD_SIZE = 100.0
V_MAX = 2.6
R_SENSE = 6.2
R_SERVICE = 3.2
S_REQ = 5
N_AGENTS = 6
N_TARGETS = 10
MAX_STEPS = 180

# Three static circular no-fly obstacles (cx, cy, radius) in [0, 100]^2
OBSTACLES = [
    (32.0, 36.0, 7.5),
    (68.0, 34.0, 7.5),
    (50.0, 68.0, 8.0),
]

# Fine evaluation lattice (25 x 25 = 625 continuous waypoint anchors across [4, 96]^2 outside obstacles)
_ANCHORS = []
for _gx in np.linspace(6.0, 94.0, 23):
    for _gy in np.linspace(6.0, 94.0, 23):
        if all(math.hypot(_gx - ox, _gy - oy) > orad + 2.0 for ox, oy, orad in OBSTACLES):
            _ANCHORS.append((float(_gx), float(_gy)))
ANCHOR_ARR = np.asarray(_ANCHORS, dtype=np.float64)   # shape (M, 2), M ~ 490


def paired_t_pvalue(diffs):
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    sd = d.std(ddof=1)
    if sd < 1e-12:
        return 1.0
    t_stat = abs(d.mean()) / (sd / math.sqrt(n))
    df = n - 1
    xs = np.linspace(0.0, t_stat, 1201)
    log_c = math.lgamma((df + 1) / 2.0) - 0.5 * math.log(df * math.pi) - math.lgamma(df / 2.0)
    ys = np.exp(log_c) * (1.0 + xs ** 2 / df) ** (-(df + 1) / 2.0)
    area = float(np.trapezoid(ys, xs) if hasattr(np, "trapezoid") else np.trapz(ys, xs))
    return max(0.0, min(1.0, 1.0 - 2.0 * area))


def continuous_step(pos, goal, v_max=V_MAX):
    """Continuous 2D kinematic step with smooth repulsive tangential steering around circular obstacles."""
    x, y = float(pos[0]), float(pos[1])
    gx, gy = float(goal[0]), float(goal[1])
    dx, dy = gx - x, gy - y
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return (x, y)
    step_len = min(v_max, dist)
    vx, vy = (dx / dist) * step_len, (dy / dist) * step_len

    # Smooth potential-field obstacle deflection
    for ox, oy, orad in OBSTACLES:
        nx, ny = x + vx - ox, y + vy - oy
        nd = math.hypot(nx, ny)
        safe_d = orad + 1.2
        if nd < safe_d:
            # Deflect tangentially around obstacle boundary
            ux, uy = (nx / max(1e-6, nd)), (ny / max(1e-6, nd))
            tx, ty = -uy, ux
            if tx * dx + ty * dy < 0:
                tx, ty = -tx, -ty
            vx = 0.35 * ux * v_max + 0.85 * tx * v_max
            vy = 0.35 * uy * v_max + 0.85 * ty * v_max
            vm = math.hypot(vx, vy)
            if vm > v_max:
                vx, vy = vx * v_max / vm, vy * v_max / vm

    nx = float(np.clip(x + vx, 2.0, WORLD_SIZE - 2.0))
    ny = float(np.clip(y + vy, 2.0, WORLD_SIZE - 2.0))
    for ox, oy, orad in OBSTACLES:
        d_o = math.hypot(nx - ox, ny - oy)
        if d_o < orad + 0.5:
            nx = ox + (nx - ox) / max(1e-6, d_o) * (orad + 0.6)
            ny = oy + (ny - oy) / max(1e-6, d_o) * (orad + 0.6)
    return (nx, ny)


def rollout_continuous(pos, goal, steps: int):
    pts = []
    cur = (float(pos[0]), float(pos[1]))
    for _ in range(max(0, int(steps))):
        cur = continuous_step(cur, goal)
        pts.append(cur)
    return pts


def age_bin_cont(age: int) -> int:
    if age <= 4:
        return 0
    elif age <= 8:
        return 1
    elif age <= 13:
        return 2
    return 3


class ContPredictor:
    """Continuous-Space Module I: Monotonic Anti-Replay + Obstacle-Aware Rollout + CUSUM Drift Weight."""
    def __init__(self, n_agents=N_AGENTS, use_cusum=True, anti_replay=True, damped=True):
        self.n_agents = n_agents
        self.use_cusum = use_cusum
        self.anti_replay = anti_replay
        self.damped = damped
        self.pos_cache = {k: {} for k in range(n_agents)}
        self.int_seg = {k: {} for k in range(n_agents)}
        self.align_hist = {k: {} for k in range(n_agents)}
        self.cusum_s = {k: {j: 0.0 for j in range(n_agents)} for k in range(n_agents)}

    def predict(self, k, now_t, vt, view_pos, view_int, view_pos_ts, view_int_ts, open_tasks, srv_prog, shared_belief=None):
        eff_pos, eff_st = {}, {}
        for j, rp in view_pos.items():
            rt = int(view_pos_ts.get(j, 0))
            prev = self.pos_cache[k].get(j)
            if self.anti_replay and prev is not None and rt < prev[1]:
                eff_pos[j], eff_st[j] = prev[0], prev[1]
            else:
                self.pos_cache[k][j] = (rp, rt)
                eff_pos[j], eff_st[j] = rp, rt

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
                    segs.append((it, tuple(rg)))
                    if len(segs) > 8:
                        del segs[:-8]
                eff_int[j] = tuple(rg)

        # Cold-start priority waypoint inference for j < k when early waypoints haven't arrived yet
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
                        sc_j, _, _ = fast_continuous_utility(shared_belief, eff_pos[j], mr)
                        inferred_int[j] = tuple(ANCHOR_ARR[int(np.argmax(sc_j))])

        pred_pos, pred_rep, act_int, safe_int, paths, ages, weights = {}, {}, {}, {}, {}, {}, {}
        for j, sp in eff_pos.items():
            if j == k:
                pred_pos[j] = sp; pred_rep[j] = sp; paths[j] = []; ages[j] = 0; weights[j] = 1.0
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
                    exp_pts = rollout_continuous(ah["sp"], ah["g"], dt)
                    exp_p = exp_pts[-1] if exp_pts else ah["sp"]
                    err_m = math.hypot(sp[0] - exp_p[0], sp[1] - exp_p[1])
                    norm_err = err_m / max(2.0, 0.55 * V_MAX * dt)
                    ema_err = 0.65 * norm_err + 0.35 * ema_err

                    if self.use_cusum:
                        mvx, mvy = sp[0] - ah["sp"][0], sp[1] - ah["sp"][1]
                        tnx, tny = g[0] - sp[0], g[1] - sp[1]
                        mvn, tnn = math.hypot(mvx, mvy), math.hypot(tnx, tny)
                        d_prev = math.hypot(ah["sp"][0] - ah["g"][0], ah["sp"][1] - ah["g"][1])
                        cos_s = (mvx * tnx + mvy * tny) / (mvn * tnn + 1e-9) if (mvn > 2.0 and tnn > 6.0) else 1.0
                        sw_flag = 1.0 if (math.hypot(ah["g"][0] - g[0], ah["g"][1] - g[1]) > 5.0 and dt * V_MAX + 4.0 < d_prev) else 0.0
                        inc = max(0.0, norm_err - 0.35) + 0.90 * max(0.0, 0.35 - cos_s) * sw_flag
                        self.cusum_s[k][j] = max(0.0, 0.82 * self.cusum_s[k][j] + inc - 0.10)

                # Border sensing-disc clipping check in continuous [0, 100]^2
                if (g[0] < 3.5 or g[0] > 96.5 or g[1] < 3.5 or g[1] > 96.5) and math.hypot(g[0] - sp[0], g[1] - sp[1]) > 25.0:
                    inst_pen += 2.4

                if is_ann and (ah is None or st > ah["st"] or math.hypot(ah["g"][0] - g[0], ah["g"][1] - g[1]) > 1.0):
                    self.align_hist[k][j] = {"g": g, "sp": sp, "st": st, "ema": ema_err}

                if self.damped:
                    c_pen = (1.15 * self.cusum_s[k][j]) if self.use_cusum else 0.0
                    z = 1.90 - 0.62 * (ema_err + inst_pen + c_pen) - 0.038 * age
                    w = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
                    if not is_ann:
                        w *= 0.80
                else:
                    w = 1.0
                weights[j] = w

                pts_all = rollout_continuous(sp, g, age)
                if pts_all and w >= 0.30:
                    idx_f = max(0, min(len(pts_all) - 1, int(round(w * len(pts_all))) - 1))
                    pred_pos[j] = pts_all[idx_f]
                    idx_r = max(0, min(len(pts_all) - 1, int(round(min(w, 0.68) * len(pts_all))) - 1))
                    pred_rep[j] = sp if age <= 3 else pts_all[idx_r]
                    skip_steps = max(2, vt - st + 1)
                    paths[j] = pts_all[skip_steps:idx_f + 1][:7] if age > 3 else []
                else:
                    pred_pos[j] = sp; pred_rep[j] = sp; paths[j] = []

                if w >= 0.30:
                    safe_int[j] = g
                    # Check if g matches an already-finished or expiring service target
                    d_to_g = math.hypot(sp[0] - g[0], sp[1] - g[1])
                    if age * V_MAX <= d_to_g + S_REQ * V_MAX + 4.0:
                        act_int[j] = g
            else:
                pred_pos[j] = sp; pred_rep[j] = sp; paths[j] = []; weights[j] = 0.30

        return eff_pos, pred_pos, pred_rep, act_int, safe_int, paths, ages, weights


def continuous_utility(belief_weights, agent_pos, mate_pts_radii, kappa_r=0.0):
    """Evaluates continuous coverage utility across all waypoint anchors ANCHOR_ARR (shape M, 2)."""
    dx_self = ANCHOR_ARR[:, 0] - agent_pos[0]
    dy_self = ANCHOR_ARR[:, 1] - agent_pos[1]
    d_self = np.hypot(dx_self, dy_self)

    # Expected uncovered target mass within R_SENSE of each anchor
    dx_a = ANCHOR_ARR[:, None, 0] - ANCHOR_ARR[None, :, 0]
    dy_a = ANCHOR_ARR[:, None, 1] - ANCHOR_ARR[None, :, 1]
    in_disc = (dx_a * dx_a + dy_a * dy_a) <= (R_SENSE * R_SENSE)
    mass = in_disc @ belief_weights

    score = mass / (1.0 + 0.045 * d_self)
    two_s2 = 2.0 * (13.5 ** 2)
    for ox, oy, r_j in mate_pts_radii:
        d_m = np.hypot(ANCHOR_ARR[:, 0] - ox, ANCHOR_ARR[:, 1] - oy)
        d_eff = np.maximum(0.0, d_m - kappa_r * float(r_j))
        score = score * (1.0 - np.exp(-(d_eff * d_eff) / two_s2))
    return score, mass, d_self


# Precompute pairwise anchor sensing adjacency once per process (pure C loop / indexing, zero Apple AMX matmul NaN!)
_DX_A = ANCHOR_ARR[:, None, 0] - ANCHOR_ARR[None, :, 0]
_DY_A = ANCHOR_ARR[:, None, 1] - ANCHOR_ARR[None, :, 1]
_IN_DISC_BOOL = ((_DX_A * _DX_A + _DY_A * _DY_A) <= (R_SENSE * R_SENSE))
_DISC_NEIGH = [np.flatnonzero(_IN_DISC_BOOL[i]) for i in range(len(ANCHOR_ARR))]


def _anchor_mass(belief_weights):
    bw = np.maximum(belief_weights, 1e-6)
    out = np.empty(len(ANCHOR_ARR), dtype=np.float64)
    for i, idx_arr in enumerate(_DISC_NEIGH):
        out[i] = float(bw[idx_arr].sum())
    return out


def fast_continuous_utility(belief_weights, agent_pos, mate_pts_radii, kappa_r=0.0):
    d_self = np.hypot(ANCHOR_ARR[:, 0] - agent_pos[0], ANCHOR_ARR[:, 1] - agent_pos[1])
    mass = _anchor_mass(belief_weights)
    score = mass / (1.0 + 0.045 * d_self)
    two_s2 = 2.0 * (14.0 ** 2)
    for ox, oy, r_j in mate_pts_radii:
        d_m = np.hypot(ANCHOR_ARR[:, 0] - ox, ANCHOR_ARR[:, 1] - oy)
        d_eff = np.maximum(0.0, d_m - kappa_r * float(r_j))
        score *= (1.0 - np.exp(-(d_eff * d_eff) / two_s2))
    return score, mass, d_self


def select_anchor_hysteresis(cur_goal, agent_pos, score_vec, rng, hyst=1.18):
    sc = score_vec + rng.random(len(score_vec)) * 1e-12
    best_idx = int(np.argmax(sc))
    best_xy = tuple(ANCHOR_ARR[best_idx])
    if cur_goal is None or math.hypot(agent_pos[0] - cur_goal[0], agent_pos[1] - cur_goal[1]) <= 2.8:
        return best_idx, best_xy
    # Find nearest anchor to cur_goal
    d_cur = np.hypot(ANCHOR_ARR[:, 0] - cur_goal[0], ANCHOR_ARR[:, 1] - cur_goal[1])
    cur_idx = int(np.argmin(d_cur))
    if d_cur[cur_idx] > 3.5 or sc[best_idx] > hyst * sc[cur_idx]:
        return best_idx, best_xy
    return cur_idx, cur_goal


def run_cont_episode(args):
    delay, loss, attack, seed, mode, q_rad, fixed_lam, wcrc_pack = args
    rng = np.random.default_rng([seed, 101])
    atk_rng = np.random.default_rng([seed, 303])

    # Spawn 6 agents around central depot (50, 50)
    agents_pos = [
        (float(50.0 + rng.uniform(-5.0, 5.0)), float(50.0 + rng.uniform(-5.0, 5.0)))
        for _ in range(N_AGENTS)
    ]
    agents_goal = [None for _ in range(N_AGENTS)]

    # Spawn 10 hidden targets outside obstacles with urgent service deadlines
    targets = []
    while len(targets) < N_TARGETS:
        tx, ty = float(rng.uniform(8.0, 92.0)), float(rng.uniform(8.0, 92.0))
        if all(math.hypot(tx - ox, ty - oy) > orad + 3.0 for ox, oy, orad in OBSTACLES):
            if all(math.hypot(tx - ex, ty - ey) > 9.0 for ex, ey, _ in targets):
                dl_t = int(rng.integers(52, 125))
                targets.append((tx, ty, dl_t))

    M = len(ANCHOR_ARR)
    # Shared edge belief over anchor points & private un-delivered observations
    shared_belief = np.ones(M, dtype=np.float64) * (N_TARGETS / float(M))
    omniscient_belief = shared_belief.copy()
    local_cleared = [np.zeros(M, dtype=bool) for _ in range(N_AGENTS)]

    discovered = {}       # tid -> (tx, ty, deadline)
    priv_disc = [set() for _ in range(N_AGENTS)]
    srv_prog = {i: 0 for i in range(N_TARGETS)}
    done_targets = set()
    lost_targets = set()

    edge_pos = {k: agents_pos[k] for k in range(N_AGENTS)}
    edge_int = {}
    edge_pos_ts = {k: 0 for k in range(N_AGENTS)}
    edge_int_ts = {k: 0 for k in range(N_AGENTS)}
    prev_edge_pos = dict(edge_pos)

    snaps = {-1: (shared_belief.copy(), dict(discovered), dict(edge_pos), dict(edge_int), dict(edge_pos_ts), dict(edge_int_ts))}
    view_t = [-1 for _ in range(N_AGENTS)]
    hist_snaps = []
    replay_buf = {}

    use_cusum = mode not in ("Memoryless_FixedCRC",)
    do_ar = mode not in ("No_AntiReplay", "Unguarded_Rollout")
    do_damp = mode not in ("Unguarded_Rollout",)
    predictor = ContPredictor(N_AGENTS, use_cusum=use_cusum, anti_replay=do_ar, damped=do_damp)

    cal_trace = []
    res_bins = {0: [], 1: [], 2: [], 3: []}
    aoi_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    cov_hit, cov_tot = 0, 0
    harm_cnt, dec_cnt, adopt_cnt = 0, 0, 0
    dup_overlap = 0
    l1_s_sum, l1_p_sum, l1_n = 0.0, 0.0, 0

    done_slot = MAX_STEPS
    for t in range(MAX_STEPS):
        # 1. Sensing & target discovery
        uplink_cleared = []
        uplink_disc = []
        for k in range(N_AGENTS):
            px, py = agents_pos[k]
            d_anc = np.hypot(ANCHOR_ARR[:, 0] - px, ANCHOR_ARR[:, 1] - py)
            swept = d_anc <= R_SENSE
            local_cleared[k] |= swept
            omniscient_belief[swept] *= 0.12
            uplink_cleared.append((k, swept))

            for tid, (tx, ty, dl_t) in enumerate(targets):
                if tid in done_targets or tid in lost_targets:
                    continue
                if math.hypot(px - tx, py - ty) <= R_SENSE:
                    priv_disc[k].add(tid)
                    uplink_disc.append((tid, (tx, ty, dl_t)))

        # 2. Agent decision making on delayed/attacked view
        for k in range(N_AGENTS):
            vt = view_t[k]
            sb, s_disc, v_pos, v_int, vp_ts, vi_ts = snaps[vt]
            v_pos, v_int, vp_ts, vi_ts = dict(v_pos), dict(v_int), dict(vp_ts), dict(vi_ts)

            if mode == "Oracle_TM":
                v_pos = {j: agents_pos[j] for j in range(N_AGENTS)}
                v_int = {j: agents_goal[j] for j in range(N_AGENTS) if agents_goal[j] is not None}
                vp_ts = {j: t for j in range(N_AGENTS)}
                vi_ts = {j: t for j in range(N_AGENTS)}
            elif attack == "replay" and len(hist_snaps) >= 6:
                if k not in replay_buf or t >= replay_buf[k][4]:
                    if atk_rng.random() < 0.42:
                        oi = max(0, len(hist_snaps) - int(atk_rng.integers(6, min(12, len(hist_snaps)) + 1)))
                        _, op, oi_map, opts, oits = hist_snaps[oi]
                        replay_buf[k] = (op, oi_map, opts, oits, t + 4)
                if k in replay_buf and t < replay_buf[k][4]:
                    op, oi_map, opts, oits, _ = replay_buf[k]
                    v_pos, v_int, vp_ts, vi_ts = dict(op), dict(oi_map), dict(opts), dict(oits)

            b_loc = sb.copy()
            b_loc[local_cleared[k]] *= 0.12
            # Emergency target-alert beacon is common knowledge upon discovery (teammate states/waypoints remain delayed in `snaps[vt]`!)
            known_t = {tid: info for tid, info in discovered.items() if tid not in done_targets and tid not in lost_targets}
            for tid in priv_disc[k]:
                if tid not in done_targets and tid not in lost_targets:
                    known_t[tid] = targets[tid]

            if mode in ("Baseline_Stale", "Oracle_TM"):
                mates_r = []
                for j in range(N_AGENTS):
                    if j == k: continue
                    if j < k and j in v_int and v_int[j] is not None:
                        mates_r.append((v_int[j][0], v_int[j][1], 0.0))
                    elif j in v_pos:
                        mates_r.append((v_pos[j][0], v_pos[j][1], 0.0))
                sc, _, _ = fast_continuous_utility(b_loc, agents_pos[k], mates_r, kappa_r=0.0)
                _, chosen_goal = select_anchor_hysteresis(agents_goal[k], agents_pos[k], sc, rng)
                # Standard greedy unclaimed target service (matching upstream GOSC commitment rule: `j < k or own != s`)
                cur_g = agents_goal[k]
                best_s, best_sl = None, None
                for tid, (tx, ty, dl_t) in known_t.items():
                    own_on_tid = (cur_g is not None and math.hypot(cur_g[0] - tx, cur_g[1] - ty) < 2.8)
                    claimed = any(
                        j != k and j in v_int and v_int[j] is not None
                        and math.hypot(v_int[j][0] - tx, v_int[j][1] - ty) < 2.8 and (j < k or not own_on_tid)
                        for j in range(N_AGENTS)
                    )
                    if claimed: continue
                    my_d = math.hypot(agents_pos[k][0] - tx, agents_pos[k][1] - ty) / V_MAX
                    sl = dl_t - t - my_d - (S_REQ - srv_prog[tid])
                    if sl < 0: continue
                    closer_free = False
                    for j in range(N_AGENTS):
                        if j == k or j not in v_pos: continue
                        gj = v_int.get(j)
                        if gj is not None and any(math.hypot(gj[0] - ox, gj[1] - oy) < 2.5 for otid, (ox, oy, _) in known_t.items() if otid != tid):
                            continue
                        jd = math.hypot(v_pos[j][0] - tx, v_pos[j][1] - ty) / V_MAX
                        if jd + 0.2 < my_d:
                            closer_free = True; break
                    if closer_free: continue
                    if best_s is None or sl < best_sl:
                        best_s, best_sl = (tx, ty), sl
                if best_s is not None:
                    chosen_goal = best_s
                agents_goal[k] = chosen_goal

            else:
                q_use = q_rad if q_rad else {0: 6.0, 1: 14.0, 2: 22.0, 3: 32.0}
                eff_pos, pf, pr, act_int, safe_int, paths, ages, weights = predictor.predict(
                    k, t, vt, v_pos, v_int, vp_ts, vi_ts, known_t, srv_prog, shared_belief=sb
                )
                for j in range(N_AGENTS):
                    if j == k or ages.get(j, 0) <= 0: continue
                    err_l2 = math.hypot(agents_pos[j][0] - pf[j][0], agents_pos[j][1] - pf[j][1])
                    err_st = math.hypot(agents_pos[j][0] - eff_pos[j][0], agents_pos[j][1] - eff_pos[j][1])
                    l1_p_sum += err_l2; l1_s_sum += err_st; l1_n += 1
                    bj = age_bin_cont(ages[j])
                    aoi_counts[bj] += 1
                    r_bound = float(q_use.get(bj, q_use.get(str(bj), 20.0)))
                    if mode == "CAL_CONT":
                        res_bins[bj].append(err_l2)
                    else:
                        cov_tot += 1
                        if err_l2 <= r_bound:
                            cov_hit += 1

                # Module III Continuous Swept-Tube Suppression
                b_eff = b_loc.copy()
                if mode != "Unguarded_Rollout":
                    not_cov = np.ones(M, dtype=np.float64)
                    for j, pts_j in paths.items():
                        if j == k or not pts_j: continue
                        wj = weights.get(j, 0.0)
                        aj = ages.get(j, 0)
                        if wj <= 0.30 or aj > 18: continue
                        qj = float(q_use.get(age_bin_cont(aj), 18.0))
                        c_scale = wj / (1.0 + 0.03 * qj)
                        hit_any = np.zeros(M, dtype=bool)
                        for (qx, qy) in pts_j:
                            hit_any |= ((ANCHOR_ARR[:, 0] - qx) ** 2 + (ANCHOR_ARR[:, 1] - qy) ** 2 <= R_SENSE ** 2)
                        not_cov[hit_any] *= (1.0 - 0.75 * c_scale)
                    b_eff *= (1.0 - 0.45 * (1.0 - not_cov))

                mates_pred_r, mates_safe_r, mates_true_r = [], [], []
                for j in range(N_AGENTS):
                    if j == k: continue
                    rj = float(q_use.get(age_bin_cont(ages.get(j, 0)), 15.0))
                    if j < k and j in act_int and act_int[j] is not None:
                        mates_pred_r.append((act_int[j][0], act_int[j][1], rj))
                    elif j in pr:
                        mates_pred_r.append((pr[j][0], pr[j][1], rj))
                    if j < k and j in safe_int and safe_int[j] is not None:
                        mates_safe_r.append((safe_int[j][0], safe_int[j][1], 0.0))
                    elif j in eff_pos:
                        mates_safe_r.append((eff_pos[j][0], eff_pos[j][1], 0.0))
                    if j < k and agents_goal[j] is not None:
                        mates_true_r.append((agents_goal[j][0], agents_goal[j][1], 0.0))
                    else:
                        mates_true_r.append((agents_pos[j][0], agents_pos[j][1], 0.0))

                u_pred, _, _ = fast_continuous_utility(b_eff, agents_pos[k], [(x, y, 0.0) for x, y, _ in mates_pred_r], kappa_r=0.0)
                u_low, _, _ = fast_continuous_utility(b_eff, agents_pos[k], mates_pred_r, kappa_r=0.25)
                u_safe, _, _ = fast_continuous_utility(b_loc, agents_pos[k], mates_safe_r, kappa_r=0.0)

                rng_st = rng.bit_generator.state
                idx_pred, xy_pred = select_anchor_hysteresis(agents_goal[k], agents_pos[k], u_pred, rng)
                rng.bit_generator.state = rng_st
                idx_safe, xy_safe = select_anchor_hysteresis(agents_goal[k], agents_pos[k], u_safe, rng)

                vp = float(u_pred[idx_pred])
                vl = float(u_low[idx_pred])
                retention = max(0.0, min(1.0, vl / (vp + 1e-12)))
                px_c, py_c = ANCHOR_ARR[idx_pred]
                far_mask = ((ANCHOR_ARR[:, 0] - px_c) ** 2 + (ANCHOR_ARR[:, 1] - py_c) ** 2) > (R_SENSE ** 2)
                v2 = float(u_pred[far_mask].max()) if np.any(far_mask) else 0.0
                margin = max(0.0, min(1.0, (vp - v2) / (vp + 1e-12)))
                mw = float(np.mean([weights[j] for j in weights if j != k]))
                mq = float(np.mean([q_use.get(age_bin_cont(ages[j]), 15.0) for j in ages if j != k]))
                psi = 0.40 * mw / (1.0 + mq / WORLD_SIZE) + 0.40 * retention + 0.20 * min(1.0, 2.5 * margin)

                if mode in ("CAL_CONT", "Unguarded_Rollout"):
                    adopt = True
                elif mode == "Memoryless_FixedCRC":
                    adopt = (psi >= fixed_lam)
                else:
                    # Ours_Full_WCRC
                    lambdas, u_curves = wcrc_pack
                    tot_a = float(sum(aoi_counts.values()))
                    q_mix = {b: (aoi_counts[b] / tot_a if tot_a > 0 else (1.0 if b == 1 else 0.0)) for b in range(4)}
                    mc = sum(q_mix[b] * u_curves[b] for b in range(4))
                    cs_alert = float(np.mean([predictor.cusum_s[k][j] for j in range(N_AGENTS) if j != k]))
                    eff_a = max(0.025, 0.05 - min(0.018, 0.012 * cs_alert))
                    hits = np.flatnonzero(mc <= eff_a)
                    lam_on = float(lambdas[int(hits[0])]) if hits.size > 0 else 1.0
                    adopt = (psi >= lam_on)

                dec_cnt += 1
                if adopt: adopt_cnt += 1
                if idx_pred != idx_safe:
                    u_true, _, _ = fast_continuous_utility(omniscient_belief, agents_pos[k], mates_true_r, kappa_r=0.0)
                    harmful = (float(u_true[idx_pred]) < 0.85 * float(u_true[idx_safe]))
                else:
                    harmful = False
                if mode == "CAL_CONT":
                    cal_trace.append((psi, harmful))
                if adopt and harmful:
                    harm_cnt += 1

                chosen_goal = xy_pred if adopt else xy_safe

                # Module III 1-to-1 Single-Capacity Continuous Target Matching
                if known_t:
                    ord_t = []
                    for tid, (tx, ty, dl_t) in known_t.items():
                        my_d = math.hypot(agents_pos[k][0] - tx, agents_pos[k][1] - ty) / V_MAX
                        sl = dl_t - t - my_d - (S_REQ - srv_prog[tid])
                        ord_t.append((sl, tid, tx, ty, my_d))
                    ord_t.sort()
                    cur_g = agents_goal[k]
                    reserved_mates = set()
                    for sl, tid, tx, ty, my_d in ord_t:
                        if sl < 0: continue
                        own_on_tid = (cur_g is not None and math.hypot(cur_g[0] - tx, cur_g[1] - ty) < 2.8)
                        claimed = any(
                            j != k and j in act_int and act_int[j] is not None
                            and math.hypot(act_int[j][0] - tx, act_int[j][1] - ty) < 2.8
                            and (j < k or not own_on_tid)
                            for j in range(N_AGENTS)
                        )
                        if claimed:
                            continue
                        best_j = None
                        best_jd = None
                        for j in range(N_AGENTS):
                            if j == k: continue
                            gj = act_int.get(j)
                            if gj is not None and any(math.hypot(gj[0] - ox, gj[1] - oy) < 2.8 for otid, (ox, oy, _) in known_t.items() if otid != tid):
                                continue
                            if mode != "Unguarded_Rollout" and j in reserved_mates and ages.get(j, 0) <= 12:
                                continue
                            pj = pf.get(j) if weights.get(j, 0.0) >= 0.40 else eff_pos.get(j)
                            if pj is None: continue
                            jd = math.hypot(pj[0] - tx, pj[1] - ty) / V_MAX
                            if jd + 0.15 < my_d:
                                if best_jd is None or jd < best_jd:
                                    best_jd = jd; best_j = j
                        if best_j is not None:
                            reserved_mates.add(best_j)
                            continue
                        chosen_goal = (tx, ty)
                        break

                agents_goal[k] = chosen_goal

        # 3. Uplink fusion & delayed/attacked broadcast
        for k, swept in uplink_cleared:
            if rng.random() > 0.15:  # 85% uplink packet decode reliability
                shared_belief[swept] *= 0.12
                edge_pos[k] = agents_pos[k]
                edge_pos_ts[k] = t
                if agents_goal[k] is not None:
                    g_send = agents_goal[k]
                    if mode != "Oracle_TM" and attack == "adaptive_drift" and atk_rng.random() < 0.55:
                        ax, ay = agents_pos[k]
                        px, py = prev_edge_pos.get(k, (ax, ay))
                        vx, vy = ax - px, ay - py
                        if math.hypot(vx, vy) < 0.5:
                            vx, vy = (1.0, 0.0) if ax < 50.0 else (-1.0, 0.0)
                        sgn = 1.0 if atk_rng.random() < 0.5 else -1.0
                        lx, ly = -sgn * vy, sgn * vx
                        nl = max(1e-6, math.hypot(lx, ly))
                        gx_a = float(np.clip(ax + 34.0 * lx / nl + 0.15 * vx, 10.0, 90.0))
                        gy_a = float(np.clip(ay + 34.0 * ly / nl + 0.15 * vy, 10.0, 90.0))
                        g_send = (gx_a, gy_a)
                    edge_int[k] = g_send
                    edge_int_ts[k] = t
                prev_edge_pos[k] = agents_pos[k]
        for tid, info in uplink_disc:
            discovered[tid] = info

        snaps[t] = (shared_belief.copy(), dict(discovered), dict(edge_pos), dict(edge_int), dict(edge_pos_ts), dict(edge_int_ts))
        if t % 2 == 0:
            hist_snaps.append((t, dict(edge_pos), dict(edge_int), dict(edge_pos_ts), dict(edge_int_ts)))

        in_blackout = (attack == "severe_shift" and (t % 18) >= 7)
        for k in range(N_AGENTS):
            if in_blackout:
                continue
            dk = (16 if k in (0, 1, 2, 3) else 4) if attack == "severe_shift" else delay
            tgt_slot = t - dk
            if tgt_slot > view_t[k] and rng.random() >= loss:
                view_t[k] = tgt_slot

        # 4. Continuous physical motion & target servicing
        for k in range(N_AGENTS):
            if agents_goal[k] is not None:
                agents_pos[k] = continuous_step(agents_pos[k], agents_goal[k])

        for i1 in range(N_AGENTS):
            for i2 in range(i1 + 1, N_AGENTS):
                if math.hypot(agents_pos[i1][0] - agents_pos[i2][0], agents_pos[i1][1] - agents_pos[i2][1]) <= R_SENSE:
                    dup_overlap += 1

        for tid, (tx, ty, dl_t) in enumerate(targets):
            if tid in done_targets or tid in lost_targets:
                continue
            if any(math.hypot(agents_pos[k][0] - tx, agents_pos[k][1] - ty) <= R_SERVICE for k in range(N_AGENTS)):
                srv_prog[tid] += 1
                if srv_prog[tid] >= S_REQ:
                    done_targets.add(tid)
                    discovered[tid] = (tx, ty, dl_t)
            if tid not in done_targets and t >= dl_t:
                lost_targets.add(tid)

        if len(done_targets) + len(lost_targets) == N_TARGETS:
            done_slot = t + 1
            break

    if mode == "CAL_CONT":
        return {"cal_trace": cal_trace, "res_bins": res_bins}

    return {
        "mode": mode, "seed": seed, "T": int(done_slot),
        "saved": len(done_targets) / float(N_TARGETS),
        "dup": int(dup_overlap),
        "risk": harm_cnt / float(max(1, dec_cnt)),
        "adopt": adopt_cnt / float(max(1, dec_cnt)),
        "cov": cov_hit / float(max(1, cov_tot)) if cov_tot > 0 else 1.0,
        "l2_stale": l1_s_sum / float(max(1, l1_n)),
        "l2_pred": l1_p_sum / float(max(1, l1_n)),
    }


if __name__ == "__main__":
    import sys
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT))
    from shadow_crc.v2_crc_core import calibrate_seed_level_crc
    from shadow_crc.v4_core import calibrate_conformal_radii
    from shadow_crc.external import calibrate_aoi_shift_wcrc
    RERUN = ROOT / "results" / "rerun"
    RERUN.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    CAL_SEEDS = list(range(8200, 8280))      # 80 independent continuous calibration seeds per stratum
    TEST_SEEDS = list(range(9300, 9420))     # 120 untouched locked continuous test seeds!

    METHODS = ["Baseline_Stale", "Unguarded_Rollout", "Memoryless_FixedCRC", "Ours_Full_WCRC", "Oracle_TM"]
    SCENARIOS = [
        ("Benign_d8_l0", 8, 0.0, "none"),
        ("Benign_d12_l5", 12, 0.5, "none"),
        ("Replay_Attack", 8, 0.2, "replay"),
        ("Severe_Shift_Blackout", 8, 0.0, "severe_shift"),
        ("Adaptive_Drift_Attack", 8, 0.0, "adaptive_drift"),
    ]

    with ProcessPoolExecutor() as pool:
        print("=== CALIBRATING CONTINUOUS 2D BENCHMARK (ContCoop2D) ===", flush=True)
        stratum_traces = {}
        merged_bins = {0: [], 1: [], 2: [], 3: []}
        for b_i, (dl_c, ls_c) in enumerate([(4, 0.0), (8, 0.0), (12, 0.3), (16, 0.5)]):
            cals = list(pool.map(run_cont_episode, [(dl_c, ls_c, "none", s, "CAL_CONT", None, 0.0, None) for s in CAL_SEEDS], chunksize=6))
            stratum_traces[b_i] = [c["cal_trace"] for c in cals]
            for c in cals:
                for bb in range(4):
                    merged_bins[bb].extend(c["res_bins"][bb])
        q_rad = calibrate_conformal_radii(merged_bins, alpha_cov=0.10)
        fixed_lam_d8, _ = calibrate_seed_level_crc(stratum_traces[1], alpha=0.05)
        wcrc_pack = calibrate_aoi_shift_wcrc(stratum_traces, alpha=0.05)
        print(f"Calibrated L2 Conformal Radii (meters): {q_rad} | Fixed d=8 lam={fixed_lam_d8:.2f}", flush=True)

        out_all = []
        for label, dl, ls, atk in SCENARIOS:
            ts = time.perf_counter()
            jobs = [(dl, ls, atk, s, m, q_rad, fixed_lam_d8, wcrc_pack) for m in METHODS for s in TEST_SEEDS]
            rows = list(pool.map(run_cont_episode, jobs, chunksize=6))
            by_m = {m: sorted([r for r in rows if r["mode"] == m], key=lambda x: x["seed"]) for m in METHODS}
            std_T = np.array([r["T"] for r in by_m["Baseline_Stale"]], dtype=float)
            summ = {}
            print(f"\n--- [ContCoop2D | {label} | n=120 Locked Seeds | {time.perf_counter()-ts:.1f}s] ---", flush=True)
            for m in METHODS:
                rs = by_m[m]
                T = np.array([r["T"] for r in rs], dtype=float)
                dT = T - std_T
                ci = 1.96 * dT.std(ddof=1) / math.sqrt(len(dT))
                pv = paired_t_pvalue(dT) if m != "Baseline_Stale" else 1.0
                sv = float(np.mean([r["saved"] for r in rs])) * 100.0
                dup = float(np.mean([r["dup"] for r in rs]))
                rsk = float(np.mean([r["risk"] for r in rs]))
                cov = float(np.mean([r["cov"] for r in rs])) * 100.0
                adp = float(np.mean([r["adopt"] for r in rs])) * 100.0
                l2s = float(np.mean([r["l2_stale"] for r in rs]))
                l2p = float(np.mean([r["l2_pred"] for r in rs]))
                summ[m] = {
                    "mean_T": float(T.mean()), "delta_T": float(dT.mean()), "ci95": float(ci), "p_raw": float(pv),
                    "saved_pct": sv, "mean_dup": dup, "risk": rsk, "cov_pct": cov, "adopt_pct": adp,
                    "l2_stale": l2s, "l2_pred": l2p,
                }
                print(f"  {m:22s}: T={T.mean():5.1f} (dT={dT.mean():+6.2f}±{ci:4.1f}, p={pv:.4f}) | sv={sv:5.1f}% | dup={dup:5.1f} | L2:{l2s:4.1f}->{l2p:4.1f}m | cov={cov:5.1f}% | risk={rsk:.4f}", flush=True)
            out_all.append({"scenario": label, "q_radii_m": q_rad, "fixed_lam_d8": fixed_lam_d8, "methods": summ})
            (RERUN / "ccfa_stage3_cont2d_120seeds.json").write_text(json.dumps(out_all, indent=2), encoding="utf-8")

    print(f"\n=== STAGE 3 CONTINUOUS 2D BENCHMARK COMPLETE in {time.perf_counter()-t0:.1f}s! ===", flush=True)
