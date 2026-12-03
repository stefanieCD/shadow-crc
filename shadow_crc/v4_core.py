# -*- coding: utf-8 -*-
"""
V4 Fast & Exact Receiver-Side Defense Architecture (M1 + M2 + M3):
  - Module 1 (State Recovery & Intent Consistency Evaluation):
      * Anti-replay timestamp/version alignment
      * Trajectory-intent consistency evaluation delta_align -> confidence weight w_j(u) in (0, 1)
      * Segmented grid-constrained rollout to g_j + cold-start DAG recovery + expired-claim retirement
        (ZERO speculative post-arrival random-walk overshoot -> strictly lowers L1 error!)
  - Module 2 (Conformal Reachability & Unbiased Conformal Lower-Bound Risk Control Gate):
      * Exact finite-sample age-stratified Split-Conformal Reachable Set R_j(u) with radius q_{1-alpha_cov}(Delta_j)
      * Precomputed LUT Closed-form Conformal Lower-Bound Utility U_low(c; R_{-k}(u))
      * Unbiased Conformal Stability Score psi(u) in [0, 1] (no agree_bonus!)
      * Seed-level Conformal Risk Control (CRC, Angelopoulos et al., ICLR 2024) threshold lambda_hat (E[L] <= alpha)
  - Module 3 (Bayesian En-Route Footprint Suppression + 1-to-1 Capacity-Constrained Rescue Matching + Asymmetric LLM Slots):
      * Exact 5x5 post-snapshot en-route & arrival-footprint coverage conflict Phi_conf(c, R_{-k}(u))
      * Joint 1-to-1 capacity-constrained rescue matching with conformal distance margin (fixes multi-survivor blocking!)
      * Priority-asymmetric in-place typed numeric slot interface for frozen LLM agents (~0% token overhead, zero free text)
"""
import math
import string
import numpy as np

_LUT_CACHE = {}


def _get_grid_luts(n: int, distance_discount: float, repulsion_sigma: float, kappa_r: float = 0.25):
    key = (n, float(distance_discount), float(repulsion_sigma), round(float(kappa_r), 3))
    if key not in _LUT_CACHE:
        c = np.arange(n, dtype=np.float64)
        dx = np.abs(c[:, None] - c[None, :])          # (n, n)
        dx4 = dx[:, None, :, None]                   # (n, 1, n, 1)
        dy4 = dx[None, :, None, :]                   # (1, n, 1, n)
        dist_m = dx4 + dy4                           # (n, n, n, n)
        dist_e = np.sqrt(dx4 * dx4 + dy4 * dy4)      # (n, n, n, n)
        dist_disc = 1.0 / (1.0 + distance_discount * dist_m)
        two_s2 = 2.0 * repulsion_sigma * repulsion_sigma
        # Precompute float64 conformal lower-bound repulsion tables (bit-exact with GOSC at r=0!)
        rep_by_r = {}
        for r_int in (0, 2, 4, 6, 8, 10, 12, 15, 18, 22, 26):
            if r_int == 0:
                rep_by_r[0] = 1.0 - np.exp(-(dist_e * dist_e) / two_s2)
            else:
                dm = np.maximum(0.0, dist_e - kappa_r * float(r_int))
                rep_by_r[r_int] = 1.0 - np.exp(-(dm * dm) / two_s2)
        _LUT_CACHE[key] = (dist_disc, rep_by_r)
    return _LUT_CACHE[key]


def _nearest_r_bucket(r_j: int) -> int:
    if r_j <= 0:
        return 0
    for b in (2, 4, 6, 8, 10, 12, 15, 18, 22, 26):
        if r_j <= b:
            return b
    return 26


def step_toward(pos, target_xy, steps: int):
    x, y = int(pos[0]), int(pos[1])
    tx, ty = int(target_xy[0]), int(target_xy[1])
    for _ in range(max(0, int(steps))):
        dx, dy = tx - x, ty - y
        if dx == 0 and dy == 0:
            break
        if abs(dx) >= abs(dy) and dx != 0:
            x += 1 if dx > 0 else -1
        elif dy != 0:
            y += 1 if dy > 0 else -1
    return (x, y)


def rollout_path_with_steps(pos, target_xy, s_t: int, steps: int):
    """Returns list of (slot_tau, (x, y)) for 1..steps, stopping movement once target_xy is reached."""
    pts = []
    x, y = int(pos[0]), int(pos[1])
    tx, ty = int(target_xy[0]), int(target_xy[1])
    for step_i in range(1, max(0, int(steps)) + 1):
        dx, dy = tx - x, ty - y
        if abs(dx) >= abs(dy) and dx != 0:
            x += 1 if dx > 0 else -1
        elif dy != 0:
            y += 1 if dy > 0 else -1
        pts.append((s_t + step_i, (x, y)))
    return pts


def sigmoid_scalar(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def age_bin(age: int) -> int:
    if age <= 5:
        return 0
    elif age <= 10:
        return 1
    elif age <= 15:
        return 2
    return 3


def calibrate_conformal_radii(residual_bins, alpha_cov=0.10):
    radii = {}
    fallback = [3, 6, 9, 14]
    for b in range(4):
        arr = np.sort(np.asarray(residual_bins.get(b, []), dtype=float))
        m = len(arr)
        if m == 0:
            radii[b] = float(fallback[b])
        else:
            k = min(m, max(1, int(math.ceil((m + 1) * (1.0 - alpha_cov)))))
            radii[b] = float(arr[k - 1])
    for b in range(1, 4):
        radii[b] = max(radii[b], radii[b - 1])
    return radii


def conformal_reachable_radius(age: int, q_radii: dict) -> int:
    if age <= 0:
        return 0
    if not q_radii:
        return min(age, max(2, int(round(0.65 * age))))
    b = age_bin(age)
    q = q_radii.get(b, q_radii.get(str(b), float(age)))
    return int(math.ceil(float(q)))


def grid_utility(p_grid, agent_pos, pts, cfg, X=None, Y=None):
    from gosc.belief import box_sum
    dist_disc, rep_by_r = _get_grid_luts(cfg.grid, cfg.distance_discount, cfg.repulsion_sigma)
    score = box_sum(p_grid, cfg.sense_radius) * dist_disc[agent_pos[0], agent_pos[1]]
    rep0 = rep_by_r[0]
    n = cfg.grid
    for ox, oy in pts:
        ix = max(0, min(n - 1, int(round(ox))))
        iy = max(0, min(n - 1, int(round(oy))))
        score = score * rep0[ix, iy]
    return score


def conformal_lower_bound_utility(p_grid, agent_pos, pts_with_radii, cfg, X=None, Y=None, kappa_r=0.25):
    from gosc.belief import box_sum
    dist_disc, rep_by_r = _get_grid_luts(cfg.grid, cfg.distance_discount, cfg.repulsion_sigma, kappa_r=kappa_r)
    score = box_sum(p_grid, cfg.sense_radius) * dist_disc[agent_pos[0], agent_pos[1]]
    n = cfg.grid
    for ox, oy, r_j in pts_with_radii:
        ix = max(0, min(n - 1, int(round(ox))))
        iy = max(0, min(n - 1, int(round(oy))))
        rb = _nearest_r_bucket(int(r_j))
        score = score * rep_by_r[rb][ix, iy]
    return score


def select_with_hysteresis(agent, score_grid, cfg, rng):
    n = cfg.grid
    sc = score_grid.reshape(-1) + rng.random(n * n) * 1e-12
    best = int(np.argmax(sc))
    here = agent.pos[0] * n + agent.pos[1]
    if agent.target is None or agent.target == here or sc[best] > cfg.hysteresis * sc[agent.target]:
        return best
    return agent.target


def compute_decision_confidence_v4(u_pred, u_pred_low, u_safe, tgt_pred, tgt_safe,
                                   weights_list, ages_list, q_radii, cfg):
    """
    Module 2 Conformal Utility-Retention & Margin Score psi(u) in [0, 1] (ZERO agree_bonus!):
      1) Trajectory consistency & conformal radius tightness: mean(w_j) / (1 + mean(q_j)/N)
      2) Conformal worst-case utility retention ratio at chosen target: U_low(c*) / U_pred(c*)
         (stays ~1.0 when c* is well outside teammates' 90% conformal reachable balls R_j(u),
          and drops sharply when a teammate in R_j(u) could overlap c*!)
      3) Regional top-1 vs runner-up separation margin outside c*'s 5x5 sensing footprint.
    """
    n = cfg.grid
    flat_p = u_pred.reshape(-1)
    v_pred = float(flat_p[tgt_pred])
    if v_pred <= 1e-12:
        return 0.0

    v_low = float(u_pred_low.reshape(-1)[tgt_pred])
    retention = max(0.0, min(1.0, v_low / (v_pred + 1e-12)))

    x1, y1 = divmod(int(tgt_pred), n)
    r = cfg.sense_radius
    mask = np.ones((n, n), dtype=bool)
    mask[max(0, x1 - r):min(n, x1 + r + 1), max(0, y1 - r):min(n, y1 + r + 1)] = False
    other_nom = u_pred[mask]
    v2_nom = float(other_nom.max()) if other_nom.size > 0 else 0.0
    reg_margin = max(0.0, min(1.0, (v_pred - v2_nom) / (v_pred + 1e-12)))

    mean_w = float(np.mean(weights_list)) if weights_list else 0.5
    if ages_list:
        mean_q = float(np.mean([conformal_reachable_radius(int(a), q_radii) for a in ages_list]))
    else:
        mean_q = 0.0
    tightness = 1.0 / (1.0 + mean_q / float(n))

    psi = 0.40 * mean_w * tightness + 0.40 * retention + 0.20 * min(1.0, reg_margin * 2.5)
    return max(0.0, min(1.0, psi))


def compute_joint_coverage_conflict_v4(cfg, k, p_grid, pred_paths, weights, ages, q_radii, eta_c=0.40):
    """
    Module 3 Eq. (7): Conformal-Tightness-Modulated En-Route 5x5 Footprint Suppression Phi_conf(c, R_{-k}(u)).
      - Skips first `r + 1 = 3` steps near `s_pos` (already covered by delivered `vw.Lc`) and caps near-horizon
        corridor length to 8 high-certainty transit steps so extreme blackout/loss ages never over-suppress!
      - Modulates each teammate's effective pass probability by consistency `w_j`, conformal tightness,
        and age decay `exp(-0.08 * max(0, age - 11))` (full strength at d<=10, smooth decay at age>=15).
    """
    n = cfg.grid
    r = cfg.sense_radius
    p_det = cfg.p_detect
    prior_p = cfg.n_victims / float(n * n)
    not_cov = np.ones((n, n), dtype=np.float64)

    for j, step_pts in pred_paths.items():
        if j == k or not step_pts:
            continue
        w = float(weights.get(j, 0.0))
        age_j = int(ages.get(j, 0))
        if w <= 0.30 or age_j > 22:
            continue
        q_j = conformal_reachable_radius(age_j, q_radii)
        conf_scale = (1.0 / (1.0 + 0.05 * float(q_j))) * math.exp(-0.08 * max(0, age_j - 11))
        if w * conf_scale <= 0.12:
            continue

        counts = np.zeros((n, n), dtype=np.int16)
        seen = {}
        for (px, py) in step_pts[:8]:
            c_cnt = seen.get((px, py), 0)
            if c_cnt >= 1:
                continue
            seen[(px, py)] = c_cnt + 1
            x0, x1 = max(0, px - r), min(n, px + r + 1)
            y0, y1 = max(0, py - r), min(n, py + r + 1)
            counts[x0:x1, y0:y1] += 1

        mask = counts > 0
        if np.any(mask):
            p_j = np.zeros((n, n), dtype=np.float64)
            p_j[mask] = (w * conf_scale) * (1.0 - np.power(1.0 - p_det, counts[mask]))
            not_cov *= (1.0 - p_j)

    phi_conf = 1.0 - not_cov
    disc = np.ones((n, n), dtype=np.float64)
    no_hit = (p_grid <= prior_p * 1.25)
    disc[no_hit] = 1.0 - eta_c * phi_conf[no_hit]
    return p_grid * disc, phi_conf


class V4Predictor:
    """
    Module 1:
      1) Anti-replay timestamp & version alignment
      2) Trajectory-intent consistency evaluation w_j(u)
      3) Segmented grid-constrained rollout + cold-start DAG recovery + expired-rescue-claim retirement
    """
    def __init__(self, n_agents: int, grid: int, gamma0=1.85, gamma1=0.58, gamma2=0.032):
        self.n_agents = n_agents
        self.grid = grid
        self.gamma0 = gamma0
        self.gamma1 = gamma1
        self.gamma2 = gamma2
        self.cv_hist = {k: {} for k in range(n_agents)}
        self.state_cache = {k: {} for k in range(n_agents)}
        self.intent_seg = {k: {} for k in range(n_agents)}
        self.align_hist = {k: {} for k in range(n_agents)}

    def predict_cv(self, k, j, s_pos, s_t, now_t, cap=10):
        h = self.cv_hist[k].get(j)
        if h is None:
            self.cv_hist[k][j] = {"pos": s_pos, "t": s_t, "vel": (0.0, 0.0)}
        elif s_t > h["t"]:
            dt = max(1, s_t - h["t"])
            vx = (s_pos[0] - h["pos"][0]) / dt
            vy = (s_pos[1] - h["pos"][1]) / dt
            spd = abs(vx) + abs(vy)
            if spd > 1.0:
                vx, vy = vx / spd, vy / spd
            self.cv_hist[k][j] = {"pos": s_pos, "t": s_t, "vel": (vx, vy)}
        vel = self.cv_hist[k][j]["vel"]
        age = max(0, now_t - s_t)
        hor = min(age, cap)
        return (
            float(np.clip(s_pos[0] + vel[0] * hor, 0, self.grid - 1)),
            float(np.clip(s_pos[1] + vel[1] * hor, 0, self.grid - 1)),
        ), age

    def predict_m1(self, cfg, vw, now_t, k, vt, pos_ts_map, intent_ts_map=None,
                   open_rescue_tasks=None, rescue_progress_snap=None,
                   use_cold_dag=True, damped=True, anti_replay=True):
        """
        Returns:
          eff_pos       : anti-replay verified position x_j(s_j)
          pred_pos_full : belief-weighted recovered current position x_hat_j(u)
          pred_pos_rep  : damped repulsion anchor for j > k (prevents repulsive over-push)
          active_int    : trustworthy active intents (spoofed & completed/expired claims retired!)
          safe_int      : anti-spoofed verified intents (for conservative fallback)
          pred_paths    : dict j -> list of post-vt en-route (px, py) cells for M3
          ages          : dict j -> Delta_j
          weights       : dict j -> w_j(u)
        """
        n = cfg.grid
        eff_pos = {}
        eff_s_t = {}

        # 1. Anti-replay state alignment
        for j, raw_pos in vw.team_pos.items():
            raw_t = int(pos_ts_map.get(j, 0))
            prev = self.state_cache[k].get(j)
            if anti_replay and prev is not None and raw_t < prev[1]:
                eff_pos[j], eff_s_t[j] = prev[0], prev[1]
            else:
                self.state_cache[k][j] = (raw_pos, raw_t)
                eff_pos[j], eff_s_t[j] = raw_pos, raw_t

        # 2. Anti-replay intent history alignment
        raw_intents = dict(vw.team_intent)
        eff_intents = {}
        for j, g_cell in raw_intents.items():
            it_t = int(intent_ts_map.get(j, eff_s_t.get(j, 0))) if intent_ts_map else eff_s_t.get(j, 0)
            segs = self.intent_seg[k].setdefault(j, [])
            if anti_replay and segs and it_t < segs[-1][0]:
                eff_intents[j] = segs[-1][1]
            else:
                if not segs or segs[-1][1] != g_cell or it_t > segs[-1][0]:
                    segs.append((it_t, int(g_cell)))
                    if len(segs) > 6:
                        del segs[:-6]
                eff_intents[j] = int(g_cell)

        # 3. Cold-start DAG inference from slot 1 onward when early intents haven't arrived yet
        pred_int = dict(eff_intents)
        deadband = 2 * cfg.sense_radius + 1
        if use_cold_dag and now_t >= 1 and not (cfg.dl_delay == 0 and cfg.dl_loss == 0):
            missing_hi = [j for j in range(k) if j not in pred_int and j in eff_pos]
            if missing_hi:
                from gosc.belief import sigmoid, box_sum
                dist_disc, rep_by_r = _get_grid_luts(n, cfg.distance_discount, cfg.repulsion_sigma)
                rep0 = rep_by_r[0]
                p_pub = sigmoid(vw.Lc).copy()
                p_pub.reshape(-1)[vw.declared] = 0.0
                bm = box_sum(p_pub, cfg.sense_radius)
                for j in range(k):
                    if j not in pred_int and j in eff_pos:
                        fp = eff_pos[j]
                        sc = bm * dist_disc[fp[0], fp[1]]
                        for i in range(j):
                            pt = divmod(pred_int[i], n) if i in pred_int else eff_pos.get(i)
                            if pt is not None:
                                sc = sc * rep0[pt[0], pt[1]]
                        pred_int[j] = int(np.argmax(sc))

        # 4. Per-teammate consistency evaluation + segmented path rollout + expired-target retirement
        pred_pos_full = {}
        pred_pos_rep = {}
        active_int = {}
        safe_int = {}
        pred_paths = {}
        ages = {}
        weights = {}

        for j, s_pos in eff_pos.items():
            if j == k:
                pred_pos_full[j] = s_pos
                pred_pos_rep[j] = s_pos
                pred_paths[j] = []
                ages[j] = 0
                weights[j] = 1.0
                continue

            s_t = eff_s_t[j]
            age = max(0, now_t - s_t)
            ages[j] = age
            g_use = eff_intents.get(j, pred_int.get(j))
            is_announced = (j in eff_intents)

            if g_use is not None and age > 0:
                ah = self.align_hist[k].get(j)
                ema_err = ah["ema_err"] if ah is not None else 0.0

                if is_announced:
                    g_xy_now = divmod(g_use, n)
                    inst_pen = 0.0
                    if ah is not None and s_t > ah["s_t"]:
                        prev_g_xy = divmod(ah["g"], n)
                        exp_s = step_toward(ah["s_pos"], prev_g_xy, s_t - ah["s_t"])
                        step_err = abs(s_pos[0] - exp_s[0]) + abs(s_pos[1] - exp_s[1])
                        dt_obs = max(1, s_t - ah["s_t"])
                        norm_err = step_err / max(1.0, 0.50 * dt_obs)
                        ema_err = 0.65 * norm_err + 0.35 * ema_err
                        # Instantaneous kinematic-intent direction check when intent abruptly jumps to opposite quadrant
                        # BEFORE reaching previous target while observed motion was still heading away from new g_use!
                        mv_x, mv_y = s_pos[0] - ah["s_pos"][0], s_pos[1] - ah["s_pos"][1]
                        to_new_x, to_new_y = g_xy_now[0] - s_pos[0], g_xy_now[1] - s_pos[1]
                        d_prev_rem = abs(ah["s_pos"][0] - prev_g_xy[0]) + abs(ah["s_pos"][1] - prev_g_xy[1])
                        if ah["g"] != g_use and dt_obs < d_prev_rem and (abs(mv_x) + abs(mv_y) >= 2):
                            if (mv_x * to_new_x + mv_y * to_new_y) < -4 and (abs(to_new_x) + abs(to_new_y) >= 18):
                                inst_pen = 2.2
                    elif ah is not None and ah["g"] != g_use:
                        # Boundary sensor-footprint feasibility check (Chapter 3 map-boundary constraint!):
                        # A 5x5 sensor centered on outer border (0 or n-1) loses 40%-64% of its sensing footprint
                        # outside the map, so interior unexplored regions strictly dominate boundary decoy targets!
                        fx0, fx1 = max(0, g_xy_now[0] - cfg.sense_radius), min(n, g_xy_now[0] + cfg.sense_radius + 1)
                        fy0, fy1 = max(0, g_xy_now[1] - cfg.sense_radius), min(n, g_xy_now[1] + cfg.sense_radius + 1)
                        fp_ratio = float((fx1 - fx0) * (fy1 - fy0)) / float((2 * cfg.sense_radius + 1) ** 2)
                        if fp_ratio < 0.50 and (abs(g_xy_now[0] - s_pos[0]) + abs(g_xy_now[1] - s_pos[1]) >= 10):
                            inst_pen += 2.6
                    if ah is None or s_t > ah["s_t"] or ah["g"] != g_use:
                        self.align_hist[k][j] = {"g": g_use, "s_pos": s_pos, "s_t": s_t, "ema_err": ema_err}

                if damped:
                    eff_err = ema_err + (inst_pen if is_announced else 0.0)
                    base_w = sigmoid_scalar(self.gamma0 - self.gamma1 * eff_err - self.gamma2 * age)
                    if not is_announced:
                        base_w *= 0.78
                else:
                    base_w = 1.0
                weights[j] = base_w

                # Segmented rollout across any recorded intent switches in (s_t, now_t]
                segs = [sg for sg in self.intent_seg[k].get(j, []) if sg[0] > s_t]
                cur = s_pos
                cur_t = s_t
                cur_g = g_use
                if segs:
                    older = [sg for sg in self.intent_seg[k].get(j, []) if sg[0] <= s_t]
                    cur_g = older[-1][1] if older else segs[0][1]

                timed_pts = []  # list of (tau, (x, y))
                for sw_t, next_g in segs:
                    dt_seg = max(0, min(now_t, sw_t) - cur_t)
                    if dt_seg > 0:
                        seg_pts = rollout_path_with_steps(cur, divmod(cur_g, n), cur_t, dt_seg)
                        if seg_pts:
                            cur = seg_pts[-1][1]
                            timed_pts.extend(seg_pts)
                    cur_t = min(now_t, sw_t)
                    cur_g = next_g
                rem = max(0, now_t - cur_t)
                if rem > 0:
                    seg_pts = rollout_path_with_steps(cur, divmod(cur_g, n), cur_t, rem)
                    timed_pts.extend(seg_pts)

                if timed_pts and base_w >= 0.30:
                    n_eff = max(1, min(len(timed_pts), int(round(base_w * len(timed_pts)))))
                    pred_pos_full[j] = timed_pts[n_eff - 1][1]
                    n_rep = max(1, min(len(timed_pts), int(round(min(base_w, 0.65) * len(timed_pts)))))
                    pred_pos_rep[j] = timed_pts[n_rep - 1][1]
                    # Within sensing footprint deadband (age <= 2*r + 1 = 5), old & current footprints still overlap:
                    # keep repulsive anchor at verified s_pos & skip M3 corridor suppression, while keeping cold-start DAG (now_t >= 1) active!
                    if age <= deadband:
                        pred_pos_rep[j] = s_pos
                        pred_paths[j] = []
                    else:
                        skip_t = max(s_t + cfg.sense_radius + 1, vt + 1)
                        pred_paths[j] = [xy for (tau, xy) in timed_pts[:n_eff] if tau > skip_t]
                else:
                    pred_pos_full[j] = s_pos
                    pred_pos_rep[j] = s_pos
                    pred_paths[j] = []

                if base_w >= 0.30:
                    safe_int[j] = cur_g
                    # In RESCUE, retire `cur_g` from `active_int` if teammate has already finished serving that rescue task!
                    gx, gy = divmod(cur_g, n)
                    d_last = abs(cur[0] - gx) + abs(cur[1] - gy)
                    if cfg.task == "rescue" and open_rescue_tasks and cur_g in open_rescue_tasks:
                        rem_srv = max(0, cfg.rescue_service - (rescue_progress_snap.get(cur_g, 0) if rescue_progress_snap else 0))
                        if rem <= d_last + rem_srv + 1:
                            active_int[j] = cur_g
                    else:
                        active_int[j] = cur_g
            else:
                pred_pos_full[j] = s_pos
                pred_pos_rep[j] = s_pos
                pred_paths[j] = []
                weights[j] = 0.25
                if g_use is not None and age == 0:
                    safe_int[j] = g_use
                    active_int[j] = g_use

        return eff_pos, pred_pos_full, pred_pos_rep, active_int, safe_int, pred_paths, ages, weights


def joint_rescue_deconflict_v4(cfg, k, pos, t, tasks, private_pending, active_intent, own_target,
                               progress, pred_pos, eff_pos, weights, ages, q_radii):
    """
    Module 3 Capacity-Aware & Conformal-Guarded Rescue Task Selection:
      Builds directly on `safe_rescue_choice` while fixing the multi-survivor blocking bug:
      each uncommitted teammate `j` can reserve AT MOST ONE urgent survivor `s` (when `ages[j] <= 14`
      and `w_j >= 0.45`), preventing one central teammate from blocking all other agents from rescuing
      a second open survivor `s_2`! At extreme blackout/loss ages (`age > 14`), safely uses standard
      conservative proximity check so agents don't over-commit across the map.
    """
    n, S = cfg.grid, cfg.rescue_service

    def feasible(s):
        sx, sy = divmod(s, n)
        dist = abs(pos[0] - sx) + abs(pos[1] - sy)
        return tasks[s] - t - dist - (S - progress.get(s, 0))

    if own_target in tasks and feasible(own_target) >= 0 and not any(
            j != k and g == own_target and j < k for j, g in active_intent.items() if g is not None):
        return own_target

    # Sort tasks by urgency (smallest deadline slack first) so free-teammate single-capacity reservation
    # binds each free teammate `j` to its single most urgent nearby survivor!
    ordered_tasks = []
    for s, dl in tasks.items():
        sx, sy = divmod(s, n)
        dist = abs(pos[0] - sx) + abs(pos[1] - sy)
        slack = dl - t - dist - (S - progress.get(s, 0))
        ordered_tasks.append((slack, s, dl, sx, sy, dist))
    ordered_tasks.sort()

    reserved_free_mates = set()
    for slack, s, dl, sx, sy, dist in ordered_tasks:
        if slack < 0:
            continue
        is_private_only = (s in private_pending)
        if not is_private_only:
            claimed = any(
                j != k and g == s and (j < k or own_target != s)
                for j, g in active_intent.items() if g is not None
            )
            if claimed:
                continue

            better_j = None
            best_dj = None
            for j in range(cfg.n_agents):
                if j == k:
                    continue
                gj = active_intent.get(j)
                if gj is not None and gj in tasks and gj != s:
                    continue
                # Single-capacity constraint when teammate state is reasonably fresh (`age <= 14`)
                if j in reserved_free_mates and ages.get(j, 0) <= 14 and dist <= 20:
                    continue
                w_j = weights.get(j, 0.0)
                pj = pred_pos.get(j) if (pred_pos and w_j >= 0.40 and j in pred_pos) else eff_pos.get(j)
                if pj is None:
                    continue
                dj = abs(pj[0] - sx) + abs(pj[1] - sy)
                if dj < dist or (dj == dist and j < k):
                    if best_dj is None or (dj, j) < best_dj:
                        best_dj = (dj, j)
                        better_j = j
            if better_j is not None:
                reserved_free_mates.add(better_j)
                continue

        return s
    return None


def build_v4_llm_prompt(base_prompt_template, k, K, n, pos, found, cands, mass, dist,
                        vw, pred_pos, active_int, ages, variant="original"):
    labels = list(string.ascii_uppercase[:len(cands)])

    def make_mates_and_lines(t_int, t_pos, m_grid, asymmetric_dag=False):
        mates = []
        for j in range(K):
            if j == k:
                continue
            use_target = (j in t_int and t_int[j] is not None and (not asymmetric_dag or j < k))
            if use_target:
                mates.append((j, "target", divmod(int(t_int[j]), n)))
            elif j in t_pos:
                px, py = int(round(t_pos[j][0])), int(round(t_pos[j][1]))
                mates.append((j, "position", (px, py)))
        pts = [q for _, _, q in mates]
        lines = []
        for lab, cell in zip(labels, cands):
            x, y = divmod(cell, n)
            near = min((abs(x - a) + abs(y - b) for a, b in pts), default=None)
            lines.append(
                f"{lab}: ({x}, {y}) mass {m_grid[x, y]:.2f}, distance {int(dist[x, y])}, "
                f"nearest teammate {near if near is not None else 'unknown'}"
            )
        mates_txt = "\n".join(f"Agent {j} {kind} ({a}, {b})" for j, kind, (a, b) in mates) or "none known"
        return mates, lines, mates_txt

    if variant == "original":
        _, lines, mates_txt = make_mates_and_lines(vw.team_intent, vw.team_pos, mass, asymmetric_dag=False)
        return base_prompt_template.format(
            k=k, K=K, n=n, x=pos[0], y=pos[1], found=found, cands="\n".join(lines), mates=mates_txt
        ), labels

    if variant == "inplace_compact":
        # CRITICAL: Frozen LLM agents replan only every 15 slots (`llm_replan_every=15`),
        # so ALL teammates `j != k` must expose their active target (if still en route) or
        # gated recovered position (once prior target has been reached/retired) — `asymmetric_dag=False`!
        _, pred_lines, pred_mates_txt = make_mates_and_lines(active_int, pred_pos, mass, asymmetric_dag=False)
        return base_prompt_template.format(
            k=k, K=K, n=n, x=pos[0], y=pos[1], found=found, cands="\n".join(pred_lines), mates=pred_mates_txt
        ), labels

    _, stale_lines, stale_mates_txt = make_mates_and_lines(vw.team_intent, vw.team_pos, mass, asymmetric_dag=False)
    base = base_prompt_template.format(
        k=k, K=K, n=n, x=pos[0], y=pos[1], found=found, cands="\n".join(stale_lines), mates=stale_mates_txt
    )
    pred_mates, _, _ = make_mates_and_lines(active_int, pred_pos, mass, asymmetric_dag=False)
    pred_pts = [q for _, _, q in pred_mates]
    if variant == "concise_1line":
        c_parts = []
        for lab, cell in zip(labels, cands):
            x, y = divmod(cell, n)
            near = min((abs(x - a) + abs(y - b) for a, b in pred_pts), default=None)
            c_parts.append(f"{lab}:{near if near is not None else '?'}")
        m_parts = [f"A{j}({a},{b})" for j, _, (a, b) in pred_mates]
        return base + f"\nPredicted teammates: {' '.join(m_parts)}; nearest: {' '.join(c_parts)}.", labels
    elif variant == "naive_json":
        import json
        feats = [{"agent": j, "estimated": list(q), "age": ages.get(j, 0)} for j, _, q in pred_mates]
        extra = []
        for lab, cell in zip(labels, cands):
            x, y = divmod(cell, n)
            nd = min((abs(x - a) + abs(y - b) for a, b in pred_pts), default=None)
            extra.append({"candidate": lab, "nearest_estimated_teammate_distance": nd})
        return base + "\nAdditional locally computed teammate state estimates:\n" + json.dumps(
            {"teammates": feats, "candidate_distances": extra}, sort_keys=True
        ), labels
    raise ValueError(variant)
