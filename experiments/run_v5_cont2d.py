# -*- coding: utf-8 -*-
"""
V5 Continuous-Space Benchmark (`ContCoop2D-V5`):
  - `--dev`    : Strictly DEV seeds (Cal 6600..6659, Test 6700..6763, n=64) for clean validation before freeze.
  - `--locked` : Strictly UNTOUCHED LOCKED seeds matching `ccfa_stage3_cont2d_120seeds.json`
                 (Cal 8200..8279, Test 9300..9419, n=120), verifying bit-exact `Baseline_Stale` parity
                 and merging V4 results (`Unguarded_Rollout`, `Memoryless_FixedCRC`, `Ours_Full_WCRC`, `Oracle_TM`).
"""
import json, math, os, subprocess, sys, time
from pathlib import Path
import numpy as np

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shadow_crc  # noqa: F401
V4 = ROOT / "results" / "baselines_v4"
RERUN = ROOT / "results" / "rerun"

from shadow_crc.v2_crc_core import calibrate_seed_level_crc, holm_bonferroni
from shadow_crc.v4_core import calibrate_conformal_radii
from shadow_crc.external import calibrate_aoi_shift_wcrc
from shadow_crc.env2_continuous_coop import (
    WORLD_SIZE, V_MAX, R_SENSE, R_SERVICE, S_REQ, N_AGENTS, N_TARGETS, MAX_STEPS,
    OBSTACLES, ANCHOR_ARR, paired_t_pvalue, continuous_step, fast_continuous_utility,
    select_anchor_hysteresis, age_bin_cont, run_cont_episode,
)
from shadow_crc.v5_cont_core import V5ContShadowEngine, compute_psi_v5_cont, age_bin_cont_v5


def run_v5_cont_ep(args):
    delay, loss, attack, seed, mode, q_rad, fixed_lam, wcrc_pack = args
    if mode in ("Baseline_Stale", "Oracle_TM", "V4_Ours_Full_WCRC", "CAL_CONT"):
        m_fwd = "Ours_Full_WCRC" if mode == "V4_Ours_Full_WCRC" else mode
        w_fwd = None
        if wcrc_pack is not None:
            lams, crvs = wcrc_pack
            w_fwd = (np.asarray(lams, dtype=np.float64), {int(k): np.asarray(v, dtype=np.float64) for k, v in crvs.items()})
        q_fwd = {int(k): float(v) for k, v in q_rad.items()} if q_rad else None
        r = run_cont_episode((delay, loss, attack, seed, m_fwd, q_fwd, fixed_lam, w_fwd))
        if mode != "CAL_CONT":
            r["mode"] = mode
        return r

    rng = np.random.default_rng([seed, 101])
    atk_rng = np.random.default_rng([seed, 303])

    agents_pos = [
        (float(50.0 + rng.uniform(-5.0, 5.0)), float(50.0 + rng.uniform(-5.0, 5.0)))
        for _ in range(N_AGENTS)
    ]
    agents_goal = [None for _ in range(N_AGENTS)]

    targets = []
    while len(targets) < N_TARGETS:
        tx, ty = float(rng.uniform(8.0, 92.0)), float(rng.uniform(8.0, 92.0))
        if all(math.hypot(tx - ox, ty - oy) > orad + 3.0 for ox, oy, orad in OBSTACLES):
            if all(math.hypot(tx - ex, ty - ey) > 9.0 for ex, ey, _ in targets):
                dl_t = int(rng.integers(52, 125))
                targets.append((tx, ty, dl_t))

    M = len(ANCHOR_ARR)
    shared_belief = np.ones(M, dtype=np.float64) * (N_TARGETS / float(M))
    omniscient_belief = shared_belief.copy()
    local_cleared = [np.zeros(M, dtype=bool) for _ in range(N_AGENTS)]

    discovered = {}
    priv_disc = [set() for _ in range(N_AGENTS)]
    srv_prog = {i: 0 for i in range(N_TARGETS)}
    done_targets, lost_targets = set(), set()

    edge_pos = {k: agents_pos[k] for k in range(N_AGENTS)}
    edge_int = {}
    edge_pos_ts = {k: 0 for k in range(N_AGENTS)}
    edge_int_ts = {k: 0 for k in range(N_AGENTS)}
    prev_edge_pos = dict(edge_pos)

    snaps = {-1: (shared_belief.copy(), dict(discovered), dict(edge_pos), dict(edge_int), dict(edge_pos_ts), dict(edge_int_ts))}
    view_t = [-1 for _ in range(N_AGENTS)]
    hist_snaps = []
    replay_buf = {}

    use_cusum = ("NoCUSUM" not in mode)
    do_ar = ("NoAR" not in mode)
    do_damp = ("NoDamp" not in mode)
    sw_str = 0.0 if ("NoSweep" in mode) else 0.65
    is_cal = mode.startswith("V5_CAL")
    engine = V5ContShadowEngine(N_AGENTS, use_cusum=use_cusum, anti_replay=do_ar, damped=do_damp)

    if q_rad:
        q_use = {int(k): float(v) for k, v in q_rad.items()}
    else:
        q_use = {0: 8.0, 1: 14.0, 2: 24.0, 3: 34.0, 4: 46.0}

    cal_trace = []
    res_bins = {0: [], 1: [], 2: [], 3: [], 4: []}
    aoi_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    cov_hit, cov_tot = 0, 0
    harm_cnt, dec_cnt, adopt_cnt, diff_cnt, adopt_diff_cnt = 0, 0, 0, 0, 0
    dup_overlap = 0
    l2_s_sum, l2_p_sum, l2_n = 0.0, 0.0, 0

    done_slot = MAX_STEPS
    for t in range(MAX_STEPS):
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

        for k in range(N_AGENTS):
            vt = view_t[k]
            sb, s_disc, v_pos, v_int, vp_ts, vi_ts = snaps[vt]
            v_pos, v_int, vp_ts, vi_ts = dict(v_pos), dict(v_int), dict(vp_ts), dict(vi_ts)

            if attack == "replay" and len(hist_snaps) >= 6:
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
            known_t = {tid: info for tid, info in discovered.items() if tid not in done_targets and tid not in lost_targets}
            for tid in priv_disc[k]:
                if tid not in done_targets and tid not in lost_targets:
                    known_t[tid] = targets[tid]

            eff_pos, pf, pr, act_int, safe_int, supp_mult, ages, weights = engine.infer(
                k, t, vt, agents_pos[k], agents_goal[k],
                v_pos, v_int, vp_ts, vi_ts, known_t, srv_prog, sb, q_rad=q_use,
                sweep_strength=sw_str, max_hor=16
            )
            for j in range(N_AGENTS):
                if j == k or ages.get(j, 0) <= 0:
                    continue
                err_l2 = math.hypot(agents_pos[j][0] - pf[j][0], agents_pos[j][1] - pf[j][1])
                err_st = math.hypot(agents_pos[j][0] - eff_pos[j][0], agents_pos[j][1] - eff_pos[j][1])
                l2_p_sum += err_l2; l2_s_sum += err_st; l2_n += 1
                bj_aoi = age_bin_cont(ages[j])
                bj_q = age_bin_cont_v5(ages[j])
                aoi_counts[bj_aoi] += 1
                r_bound = float(q_use.get(bj_q, 25.0))
                if is_cal:
                    res_bins[bj_q].append(err_l2)
                else:
                    cov_tot += 1
                    if err_l2 <= r_bound:
                        cov_hit += 1

            b_eff = b_loc * supp_mult

            mates_pred_r, mates_safe_r, mates_true_r = [], [], []
            for j in range(N_AGENTS):
                if j == k: continue
                rj = float(q_use.get(age_bin_cont_v5(ages.get(j, 0)), 15.0))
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

            psi = compute_psi_v5_cont(
                u_pred, u_low, u_safe, idx_pred, idx_safe,
                [weights[j] for j in weights if j != k],
                [ages[j] for j in ages if j != k],
                q_use
            )

            if is_cal or mode == "V5_NoGate":
                adopt = True
            elif "FixedCRC" in mode:
                adopt = (psi >= fixed_lam)
            else:
                lambdas, u_curves = wcrc_pack
                lambdas = np.asarray(lambdas, dtype=np.float64)
                tot_a = float(sum(aoi_counts.values()))
                q_mix = {b: (aoi_counts[b] / tot_a if tot_a > 0 else (1.0 if b == 1 else 0.0)) for b in range(4)}
                mc = sum(q_mix[b] * np.asarray(u_curves[str(b)] if str(b) in u_curves else u_curves[b], dtype=np.float64) for b in range(4))
                cs_alert = float(np.mean([engine.cusum_s[k][j] for j in range(N_AGENTS) if j != k]))
                eff_a = max(0.025, 0.05 - min(0.018, 0.010 * cs_alert))
                hits = np.flatnonzero(mc <= eff_a)
                lam_on = float(lambdas[int(hits[0])]) if hits.size > 0 else 1.0
                adopt = (psi >= lam_on)

            dec_cnt += 1
            if adopt: adopt_cnt += 1
            if idx_pred != idx_safe:
                diff_cnt += 1
                if adopt: adopt_diff_cnt += 1
                u_true, _, _ = fast_continuous_utility(omniscient_belief, agents_pos[k], mates_true_r, kappa_r=0.0)
                harmful = (float(u_true[idx_pred]) < 0.85 * float(u_true[idx_safe]))
            else:
                harmful = False
            if is_cal:
                cal_trace.append((psi, harmful))
            if adopt and harmful:
                harm_cnt += 1

            chosen_goal = xy_pred if adopt else xy_safe

            # V5 Module III: Capacity-aware continuous target matching on full known targets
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
                        if j in reserved_mates and ages.get(j, 0) <= 12:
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

        # 3. Uplink & delayed/attacked broadcast (100% identical to env2_continuous_coop)
        for k, swept in uplink_cleared:
            if rng.random() > 0.15:
                shared_belief[swept] *= 0.12
                edge_pos[k] = agents_pos[k]
                edge_pos_ts[k] = t
                if agents_goal[k] is not None:
                    g_send = agents_goal[k]
                    if attack == "adaptive_drift" and atk_rng.random() < 0.55:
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

        # 4. Continuous physical motion & servicing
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

    if is_cal:
        return {"cal_trace": cal_trace, "res_bins": res_bins}

    return {
        "mode": mode, "seed": seed, "T": int(done_slot),
        "saved": len(done_targets) / float(N_TARGETS),
        "dup": int(dup_overlap),
        "risk": harm_cnt / float(max(1, dec_cnt)),
        "adopt": adopt_cnt / float(max(1, dec_cnt)),
        "sw_ret": adopt_diff_cnt / float(max(1, diff_cnt)) * 100.0,
        "cov": cov_hit / float(max(1, cov_tot)) if cov_tot > 0 else 1.0,
        "l2_stale": l2_s_sum / float(max(1, l2_n)),
        "l2_pred": l2_p_sum / float(max(1, l2_n)),
    }


def fanout(jobs, n_workers=8):
    chunks = [jobs[i::n_workers] for i in range(n_workers)]
    procs = []
    for ch in chunks:
        if not ch: continue
        p = subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        p.stdin.write(json.dumps(ch))
        p.stdin.flush()
        p.stdin.close()
        procs.append(p)
    res = []
    for p in procs:
        out = p.stdout.read()
        err = p.stderr.read()
        p.wait()
        if p.returncode != 0:
            raise RuntimeError(f"Worker failed: {err}")
        res.extend(json.loads(out))
    return res


def calibrate_conformal_radii_nbins(residual_bins, n_bins=5, alpha_cov=0.10):
    radii = {}
    fallback = [8.0, 14.0, 24.0, 36.0, 48.0]
    for b in range(n_bins):
        arr = np.sort(np.asarray(residual_bins.get(b, []), dtype=float))
        m = len(arr)
        if m == 0:
            radii[b] = float(fallback[min(b, len(fallback) - 1)])
        else:
            k = min(m, max(1, int(math.ceil((m + 1) * (1.0 - alpha_cov)))))
            radii[b] = float(arr[k - 1])
    for b in range(1, n_bins):
        radii[b] = max(radii[b], radii[b - 1])
    return radii


def serialize_wcrc(wcrc_pack):
    lambdas, curves = wcrc_pack
    return [lambdas.tolist(), {str(b): curves[b].tolist() for b in curves}]


if __name__ == "__main__":
    if "--worker" in sys.argv:
        payload = json.loads(sys.stdin.read())
        sys.stdout.write(json.dumps([run_v5_cont_ep(tuple(j)) for j in payload]))
        sys.exit(0)

    is_locked = ("--locked" in sys.argv)
    t0 = time.perf_counter()

    if is_locked:
        CAL_SEEDS = list(range(8200, 8280))      # 80 untouched cal seeds/stratum (matches V4 exact!)
        TEST_SEEDS = list(range(9300, 9420))     # 120 untouched locked test seeds (matches V4 exact!)
        LIVE_METHODS = ["Baseline_Stale", "V5_NoSweep_WCRC", "V5_NoGate", "V5_FixedCRC", "V5_Ours_Full_WCRC"]
        v4_lookup = {
            sc["scenario"]: sc for sc in json.loads((V4 / "ccfa_stage3_cont2d_120seeds.json").read_text())
        }
        tag = "LOCKED (n=120)"
    else:
        CAL_SEEDS = list(range(6600, 6660))      # 60 DEV cal seeds/stratum
        TEST_SEEDS = list(range(6700, 6764))     # 64 DEV test seeds
        LIVE_METHODS = ["Baseline_Stale", "V4_Ours_Full_WCRC", "V5_NoGate", "V5_FixedCRC", "V5_Ours_Full_WCRC"]
        v4_lookup = {}
        tag = "DEV (n=64)"

    SCENARIOS = [
        ("Benign_d8_l0", 8, 0.0, "none"),
        ("Benign_d12_l5", 12, 0.5, "none"),
        ("Replay_Attack", 8, 0.2, "replay"),
        ("Severe_Shift_Blackout", 8, 0.0, "severe_shift"),
        ("Adaptive_Drift_Attack", 8, 0.0, "adaptive_drift"),
    ]

    print(f"=== V5 ContCoop2D {tag} — CALIBRATING 4 AoI STRATA ===", flush=True)
    stratum_traces = {}
    merged_bins = {0: [], 1: [], 2: [], 3: [], 4: []}
    for b_i, (dl_c, ls_c) in enumerate([(4, 0.0), (8, 0.0), (12, 0.3), (16, 0.5)]):
        cals = fanout([(dl_c, ls_c, "none", s, "V5_CAL", None, 0.0, None) for s in CAL_SEEDS], n_workers=8)
        stratum_traces[b_i] = [c["cal_trace"] for c in cals]
        for c in cals:
            for bb in range(5):
                merged_bins[bb].extend(c["res_bins"][str(bb)])
    q_rad = calibrate_conformal_radii_nbins(merged_bins, n_bins=5, alpha_cov=0.10)
    fixed_lam_d8, cal_r_d8 = calibrate_seed_level_crc(stratum_traces[1], alpha=0.05, grid_steps=201)
    wcrc_pack = serialize_wcrc(calibrate_aoi_shift_wcrc(stratum_traces, alpha=0.05, grid_steps=201))
    print(f"V5 L2 Radii (m): { {k: round(v,2) for k,v in q_rad.items()} } | Fixed d=8 lam={fixed_lam_d8:.3f} (cal_r={cal_r_d8:.4f})", flush=True)

    # Also calibrate V4 on DEV (for fair DEV comparison) or V5_NoSweep_WCRC when locked
    q_ns, wcrc_ns = q_rad, wcrc_pack
    q_v4, wcrc_v4 = q_rad, wcrc_pack
    if not is_locked:
        v4_traces = {}
        v4_bins = {0: [], 1: [], 2: [], 3: []}
        for b_i, (dl_c, ls_c) in enumerate([(4, 0.0), (8, 0.0), (12, 0.3), (16, 0.5)]):
            cals = fanout([(dl_c, ls_c, "none", s, "CAL_CONT", None, 0.0, None) for s in CAL_SEEDS], n_workers=8)
            v4_traces[b_i] = [c["cal_trace"] for c in cals]
            for c in cals:
                for bb in range(4):
                    v4_bins[bb].extend(c["res_bins"][str(bb)])
        q_v4 = calibrate_conformal_radii(v4_bins, alpha_cov=0.10)
        wcrc_v4 = serialize_wcrc(calibrate_aoi_shift_wcrc(v4_traces, alpha=0.05))
    else:
        ns_traces = {}
        ns_bins = {0: [], 1: [], 2: [], 3: [], 4: []}
        for b_i, (dl_c, ls_c) in enumerate([(4, 0.0), (8, 0.0), (12, 0.3), (16, 0.5)]):
            cals = fanout([(dl_c, ls_c, "none", s, "V5_CAL_NoSweep", None, 0.0, None) for s in CAL_SEEDS], n_workers=8)
            ns_traces[b_i] = [c["cal_trace"] for c in cals]
            for c in cals:
                for bb in range(5):
                    ns_bins[bb].extend(c["res_bins"][str(bb)])
        q_ns = calibrate_conformal_radii_nbins(ns_bins, n_bins=5, alpha_cov=0.10)
        wcrc_ns = serialize_wcrc(calibrate_aoi_shift_wcrc(ns_traces, alpha=0.05, grid_steps=201))

    out_all = []
    for label, dl, ls, atk in SCENARIOS:
        ts = time.perf_counter()
        jobs = []
        for m in LIVE_METHODS:
            if m == "V5_NoSweep_WCRC":
                jobs += [(dl, ls, atk, s, m, q_ns, 0.0, wcrc_ns) for s in TEST_SEEDS]
            elif m == "V4_Ours_Full_WCRC":
                jobs += [(dl, ls, atk, s, m, q_v4, 0.0, wcrc_v4) for s in TEST_SEEDS]
            else:
                jobs += [(dl, ls, atk, s, m, q_rad, fixed_lam_d8, wcrc_pack) for s in TEST_SEEDS]
        rows = fanout(jobs, n_workers=8)
        by_m = {m: sorted([r for r in rows if r["mode"] == m], key=lambda x: x["seed"]) for m in LIVE_METHODS}
        std_T = np.array([r["T"] for r in by_m["Baseline_Stale"]], dtype=float)

        if is_locked:
            v4_std = float(v4_lookup[label]["methods"]["Baseline_Stale"]["mean_T"])
            assert abs(float(std_T.mean()) - v4_std) < 1e-6, f"ContCoop2D Baseline_Stale mismatch on {label}: {std_T.mean()} vs {v4_std}"

        summ = {}
        print(f"\n--- [ContCoop2D-V5 | {label} | {tag} | {time.perf_counter()-ts:.1f}s] ---", flush=True)
        for m in LIVE_METHODS:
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
            print(f"  {m:20s}: T={T.mean():5.1f} (dT={dT.mean():+6.2f}±{ci:4.1f}, p={pv:.4f}) | sv={sv:5.1f}% | dup={dup:5.1f} | L2:{l2s:4.1f}->{l2p:4.1f}m | cov={cov:5.1f}% | risk={rsk:.4f} | adp={adp:5.1f}%", flush=True)

        if is_locked:
            for vm in ("Unguarded_Rollout", "Memoryless_FixedCRC", "Ours_Full_WCRC", "Oracle_TM"):
                k_out = f"V4_{vm}" if vm != "Oracle_TM" else vm
                summ[k_out] = v4_lookup[label]["methods"][vm]
            v4d = summ["V4_Ours_Full_WCRC"]
            print(f"  {'V4_Ours_Full_WCRC':20s}: T={v4d['mean_T']:5.1f} (dT={v4d['delta_T']:+6.2f}±{v4d['ci95']:4.1f}, p={v4d['p_raw']:.4f}) | sv={v4d['saved_pct']:5.1f}% | dup={v4d['mean_dup']:5.1f} | cov={v4d['cov_pct']:5.1f}% | risk={v4d['risk']:.4f} [V4]", flush=True)

        out_all.append({"scenario": label, "q_radii_m": q_rad, "fixed_lam_d8": float(fixed_lam_d8), "methods": summ})

    # Holm-Bonferroni across 5 scenarios for both V5_Ours_Full_WCRC and V5_FixedCRC
    for m_h in ("V5_Ours_Full_WCRC", "V5_FixedCRC"):
        p_raws = [sc["methods"][m_h]["p_raw"] for sc in out_all]
        for sc, ph in zip(out_all, holm_bonferroni(p_raws)):
            sc["methods"][m_h]["p_holm"] = ph

    print(f"\n=== ContCoop2D-V5 {tag} 5-SCENARIO SUMMARY ===", flush=True)
    summary_keys = ["V4_Ours_Full_WCRC", "V5_NoSweep_WCRC", "V5_NoGate", "V5_FixedCRC", "V5_Ours_Full_WCRC", "Oracle_TM"] if is_locked else ["V4_Ours_Full_WCRC", "V5_NoGate", "V5_FixedCRC", "V5_Ours_Full_WCRC"]
    for m in summary_keys:
        vals = [sc["methods"][m] for sc in out_all if m in sc["methods"]]
        if not vals: continue
        mdT = float(np.mean([v["delta_T"] for v in vals]))
        sv = float(np.mean([v["saved_pct"] for v in vals]))
        fa = sum(1 for v in vals if v["delta_T"] < 0)
        sig = sum(1 for v in vals if v["delta_T"] < 0 and v["p_raw"] < 0.05)
        sig_h = sum(1 for v in vals if v["delta_T"] < 0 and v.get("p_holm", 1.0) < 0.05)
        pr = sum(1 for v in vals if v["risk"] <= 0.05)
        pc = sum(1 for v in vals if v["cov_pct"] >= 90.0)
        mr = float(np.mean([v["risk"] for v in vals]))
        print(f"  {m:20s}: mean_dT={mdT:+6.2f} | faster={fa}/5 | p<.05:{sig}/5 (Holm:{sig_h}/5) | sv={sv:5.2f}% | risk={mr:.4f} ({pr}/5<=5%) | cov>=90%:{pc}/5", flush=True)

    RERUN.mkdir(parents=True, exist_ok=True)
    out_file = RERUN / ("v5_cont2d_locked_120seeds.json" if is_locked else "v5_cont2d_dev_64seeds.json")
    out_file.write_text(json.dumps(out_all, indent=2), encoding="utf-8")
    print(f"Wrote {out_file} in {time.perf_counter()-t0:.1f}s", flush=True)
