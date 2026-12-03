# -*- coding: utf-8 -*-
"""
V5 Continuous-Space Frozen-LLM Closed-Loop Benchmark (`ContCoop2D-V5` + Local Apple Silicon MLX)
Evaluates Heterogeneous Teams (4 Frozen LLM Agents + 2 Continuous Controllers) in Continuous
[0, 100]^2 m Obstacle-Constrained Workspace (delay=12, loss=0.4), n=16 locked seeds (9700..9715):
  - Baseline_Stale       : Delayed continuous coordinates & nearest distances
  - Concise_1Line_Append : Appends 1-line predicted continuous coordinates (+token overhead)
  - V4_InPlace_WCRC      : Previous V4 ContPredictor + WCRC + In-Place Slots
  - V5_InPlace_WCRC      : FROZEN V5 (Closed-Loop Continuous Shadow Rollout + Swept-Disc
                           Suppression + psi_v5 AoI-WCRC + In-Place Slots at ~0% token overhead)
  - Oracle_ZeroDelay     : Ideal zero-delay continuous coordinates & waypoints
"""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import concurrent.futures, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import shadow_crc  # noqa: F401
V4 = ROOT / "results" / "baselines_v4"
RERUN = ROOT / "results" / "rerun"
LOCKED = ROOT / "results"

from shadow_crc.external import (
    LocalMLXServer, LocalAuditedMLXBackend,
    pick_continuous_candidates, build_cont_llm_prompt, run_cont_llm_ep,
)
from shadow_crc.env2_continuous_coop import (
    WORLD_SIZE, V_MAX, R_SENSE, R_SERVICE, S_REQ, N_AGENTS, N_TARGETS, MAX_STEPS,
    OBSTACLES, ANCHOR_ARR, continuous_step, fast_continuous_utility,
    select_anchor_hysteresis, age_bin_cont, paired_t_pvalue,
)
from shadow_crc.v5_cont_core import V5ContShadowEngine, compute_psi_v5_cont, age_bin_cont_v5
from shadow_crc.model_paths import PUBLIC_MLX_IDS, parse_model_path_args, resolve_model_dir


def run_v5_cont_llm_ep(model_tag, seed, mode, q_v4, wcrc_v4, q_v5, wcrc_v5, backend):
    if mode in ("Baseline_Stale", "Concise_1Line_Append", "Oracle_ZeroDelay"):
        return run_cont_llm_ep(model_tag, seed, mode, q_v4, wcrc_v4, backend)
    if mode == "V4_InPlace_WCRC":
        r = run_cont_llm_ep(model_tag, seed, "Ours_InPlace_WCRC", q_v4, wcrc_v4, backend)
        r["mode"] = "V4_InPlace_WCRC"
        return r

    # V5_InPlace_WCRC
    LLM_IDS = (0, 1, 2, 3)
    REPLAN_EVERY = 10
    delay, loss = 12, 0.4
    rng = np.random.default_rng([seed, 101])
    plan_rng = np.random.default_rng([seed, 505])

    agents_pos = [(float(50.0 + rng.uniform(-5.0, 5.0)), float(50.0 + rng.uniform(-5.0, 5.0))) for _ in range(N_AGENTS)]
    agents_goal = [None for _ in range(N_AGENTS)]
    last_llm_t = [-999 for _ in range(N_AGENTS)]

    targets = []
    while len(targets) < N_TARGETS:
        tx, ty = float(rng.uniform(8.0, 92.0)), float(rng.uniform(8.0, 92.0))
        if all(math.hypot(tx - ox, ty - oy) > orad + 3.0 for ox, oy, orad in OBSTACLES):
            if all(math.hypot(tx - ex, ty - ey) > 9.0 for ex, ey, _ in targets):
                targets.append((tx, ty, int(rng.integers(52, 125))))

    M = len(ANCHOR_ARR)
    shared_belief = np.ones(M, dtype=np.float64) * (N_TARGETS / float(M))
    local_cleared = [np.zeros(M, dtype=bool) for _ in range(N_AGENTS)]
    discovered = {}
    priv_disc = [set() for _ in range(N_AGENTS)]
    srv_prog = {i: 0 for i in range(N_TARGETS)}
    done_targets, lost_targets = set(), set()

    edge_pos = {k: agents_pos[k] for k in range(N_AGENTS)}
    edge_int = {}
    edge_pos_ts = {k: 0 for k in range(N_AGENTS)}
    edge_int_ts = {k: 0 for k in range(N_AGENTS)}
    snaps = {-1: (shared_belief.copy(), dict(discovered), dict(edge_pos), dict(edge_int), dict(edge_pos_ts), dict(edge_int_ts))}
    view_t = [-1 for _ in range(N_AGENTS)]

    engine = V5ContShadowEngine(N_AGENTS, use_cusum=True, anti_replay=True, damped=True)
    q_use = {int(k): float(v) for k, v in q_v5.items()}
    lambdas, u_curves = wcrc_v5
    aoi_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    dup_overlap = 0
    calls, valid_calls, p_toks = 0, 0, 0
    done_slot = MAX_STEPS

    for t in range(MAX_STEPS):
        uplink_cleared, uplink_disc = [], []
        for k in range(N_AGENTS):
            px, py = agents_pos[k]
            swept = np.hypot(ANCHOR_ARR[:, 0] - px, ANCHOR_ARR[:, 1] - py) <= R_SENSE
            local_cleared[k] |= swept
            uplink_cleared.append((k, swept))
            for tid, (tx, ty, dl_t) in enumerate(targets):
                if tid not in done_targets and tid not in lost_targets and math.hypot(px - tx, py - ty) <= R_SENSE:
                    priv_disc[k].add(tid)
                    uplink_disc.append((tid, (tx, ty, dl_t)))

        for k in range(N_AGENTS):
            vt = view_t[k]
            sb, s_disc, v_pos, v_int, vp_ts, vi_ts = snaps[vt]
            v_pos, v_int, vp_ts, vi_ts = dict(v_pos), dict(v_int), dict(vp_ts), dict(vi_ts)

            b_loc = sb.copy()
            b_loc[local_cleared[k]] *= 0.12
            known_t = {tid: info for tid, info in discovered.items() if tid not in done_targets and tid not in lost_targets}
            for tid in priv_disc[k]:
                if tid not in done_targets and tid not in lost_targets:
                    known_t[tid] = targets[tid]

            need_llm = (
                k in LLM_IDS and (
                    agents_goal[k] is None
                    or math.hypot(agents_pos[k][0] - agents_goal[k][0], agents_pos[k][1] - agents_goal[k][1]) <= 3.8
                    or (t - last_llm_t[k] >= REPLAN_EVERY)
                )
            )

            eff_pos, pf, pr, act_int, safe_int, supp_mult, ages, weights = engine.infer(
                k, t, vt, agents_pos[k], agents_goal[k],
                v_pos, v_int, vp_ts, vi_ts, known_t, srv_prog, sb, q_rad=q_use,
                sweep_strength=0.65, max_hor=16
            )
            for j in range(N_AGENTS):
                if j != k and ages.get(j, 0) > 0:
                    aoi_counts[age_bin_cont(ages[j])] += 1

            b_eff = b_loc * supp_mult
            mates_pred_r, mates_safe_r = [], []
            for j in range(N_AGENTS):
                if j == k: continue
                rj = float(q_use.get(age_bin_cont_v5(ages.get(j, 0)), 18.0))
                if j < k and j in act_int and act_int[j] is not None:
                    mates_pred_r.append((act_int[j][0], act_int[j][1], rj))
                elif j in pr:
                    mates_pred_r.append((pr[j][0], pr[j][1], rj))
                if j < k and j in safe_int and safe_int[j] is not None:
                    mates_safe_r.append((safe_int[j][0], safe_int[j][1], 0.0))
                elif j in eff_pos:
                    mates_safe_r.append((eff_pos[j][0], eff_pos[j][1], 0.0))

            u_pred, _, _ = fast_continuous_utility(b_eff, agents_pos[k], [(x, y, 0.0) for x, y, _ in mates_pred_r], kappa_r=0.0)
            u_low, _, _ = fast_continuous_utility(b_eff, agents_pos[k], mates_pred_r, kappa_r=0.25)
            u_safe, _, _ = fast_continuous_utility(b_loc, agents_pos[k], mates_safe_r, kappa_r=0.0)

            rng_st = rng.bit_generator.state
            idx_p, xy_p = select_anchor_hysteresis(agents_goal[k], agents_pos[k], u_pred, rng)
            rng.bit_generator.state = rng_st
            idx_s, xy_s = select_anchor_hysteresis(agents_goal[k], agents_pos[k], u_safe, rng)

            psi = compute_psi_v5_cont(
                u_pred, u_low, u_safe, idx_p, idx_s,
                [weights[j] for j in weights if j != k],
                [ages[j] for j in ages if j != k],
                q_use
            )
            tot_a = float(sum(aoi_counts.values()))
            q_mix = {b: (aoi_counts[b] / tot_a if tot_a > 0 else (1.0 if b == 1 else 0.0)) for b in range(4)}
            mc = sum(q_mix[b] * u_curves[b] for b in range(4))
            hits = np.flatnonzero(mc <= 0.05)
            lam_on = float(lambdas[int(hits[0])]) if hits.size > 0 else 1.0
            adopt = (psi >= lam_on)

            if k in LLM_IDS:
                if need_llm:
                    use_b = b_eff if adopt else b_loc
                    use_p = pf if adopt else eff_pos
                    use_i = act_int if adopt else safe_int
                    cands, mass, d_self = pick_continuous_candidates(use_b, agents_pos[k], 5, plan_rng)
                    if cands:
                        prm, labs = build_cont_llm_prompt(k, agents_pos[k], len(done_targets), cands, mass, d_self, v_pos, v_int, use_p, use_i, "inplace")
                        rec = backend.call(prm, labs)
                        ch = (rec.get("parsed") or {}).get("choice")
                        ok = (rec.get("status") == "success" and ch in labs)
                        calls += 1; valid_calls += int(ok)
                        p_toks += int((rec.get("usage") or {}).get("prompt_tokens", 0))
                        agents_goal[k] = tuple(ANCHOR_ARR[cands[labs.index(ch)] if ok else cands[0]])
                        last_llm_t[k] = t
            else:
                agents_goal[k] = xy_p if adopt else xy_s

            # Capacity-aware continuous target deconfliction
            if known_t:
                ord_t = sorted(
                    ((dl_t - t - math.hypot(agents_pos[k][0] - tx, agents_pos[k][1] - ty) / V_MAX - (S_REQ - srv_prog[tid]),
                      tid, tx, ty, math.hypot(agents_pos[k][0] - tx, agents_pos[k][1] - ty) / V_MAX)
                     for tid, (tx, ty, dl_t) in known_t.items())
                )
                cur_g = agents_goal[k]
                reserved = set()
                for sl, tid, tx, ty, my_d in ord_t:
                    if sl < 0: continue
                    own_on = (cur_g is not None and math.hypot(cur_g[0] - tx, cur_g[1] - ty) < 2.8)
                    claimed = any(
                        j != k and j in act_int and act_int[j] is not None
                        and math.hypot(act_int[j][0] - tx, act_int[j][1] - ty) < 2.8
                        and (j < k or not own_on)
                        for j in range(N_AGENTS)
                    )
                    if claimed: continue
                    best_j, best_jd = None, None
                    for j in range(N_AGENTS):
                        if j == k: continue
                        gj = act_int.get(j)
                        if gj is not None and any(math.hypot(gj[0] - ox, gj[1] - oy) < 2.8 for otid, (ox, oy, _) in known_t.items() if otid != tid):
                            continue
                        if j in reserved and ages.get(j, 0) <= 12: continue
                        pj = pf.get(j) if weights.get(j, 0.0) >= 0.40 else eff_pos.get(j)
                        if pj is None: continue
                        jd = math.hypot(pj[0] - tx, pj[1] - ty) / V_MAX
                        if jd + 0.15 < my_d and (best_jd is None or jd < best_jd):
                            best_jd = jd; best_j = j
                    if best_j is not None:
                        reserved.add(best_j)
                        continue
                    agents_goal[k] = (tx, ty)
                    break

        for k, swept in uplink_cleared:
            if rng.random() > 0.15:
                shared_belief[swept] *= 0.12
                edge_pos[k] = agents_pos[k]; edge_pos_ts[k] = t
                if agents_goal[k] is not None:
                    edge_int[k] = agents_goal[k]; edge_int_ts[k] = t
        for tid, info in uplink_disc:
            discovered[tid] = info
        snaps[t] = (shared_belief.copy(), dict(discovered), dict(edge_pos), dict(edge_int), dict(edge_pos_ts), dict(edge_int_ts))
        for k in range(N_AGENTS):
            tgt_slot = t - delay
            if tgt_slot > view_t[k] and rng.random() >= loss:
                view_t[k] = tgt_slot
        for k in range(N_AGENTS):
            if agents_goal[k] is not None:
                agents_pos[k] = continuous_step(agents_pos[k], agents_goal[k])
        for i1 in range(N_AGENTS):
            for i2 in range(i1 + 1, N_AGENTS):
                if math.hypot(agents_pos[i1][0] - agents_pos[i2][0], agents_pos[i1][1] - agents_pos[i2][1]) <= R_SENSE:
                    dup_overlap += 1
        for tid, (tx, ty, dl_t) in enumerate(targets):
            if tid in done_targets or tid in lost_targets: continue
            if any(math.hypot(agents_pos[k][0] - tx, agents_pos[k][1] - ty) <= R_SERVICE for k in range(N_AGENTS)):
                srv_prog[tid] += 1
                if srv_prog[tid] >= S_REQ:
                    done_targets.add(tid); discovered[tid] = (tx, ty, dl_t)
            if tid not in done_targets and t >= dl_t:
                lost_targets.add(tid)
        if len(done_targets) + len(lost_targets) == N_TARGETS:
            done_slot = t + 1
            break

    out = {
        "model": model_tag, "mode": mode, "seed": seed, "T": int(done_slot),
        "saved": len(done_targets) / float(N_TARGETS), "dup": int(dup_overlap),
        "calls": calls, "valid_calls": valid_calls,
        "prompt_tok_per_call": p_toks / float(max(1, calls)),
    }
    print(f"  [CONT-LLM DONE] {model_tag:12s} | {mode:20s} | s={seed} | T={out['T']:3d} | sv={out['saved']*100:5.1f}% | tok={out['prompt_tok_per_call']:5.1f} | {valid_calls}/{calls} ok", flush=True)
    return out


if __name__ == "__main__":
    t0 = time.perf_counter()
    cli_paths = parse_model_path_args(sys.argv)
    catalog = [("qwen3_4b", 4), ("llama31_8b", 4)]
    runnable = []
    for m_tag, conc in catalog:
        snap = resolve_model_dir(m_tag, cli_paths)
        if snap is None:
            print(
                f"[SKIP] {m_tag}: no local weight directory. Public id {PUBLIC_MLX_IDS[m_tag]}. "
                f"Pass --model-path {m_tag}=DIR or set the matching SHADOW_CRC_MODEL_* variable.",
                flush=True,
            )
            continue
        runnable.append((m_tag, snap, conc))
    if not runnable:
        print("[SKIP] No local MLX weight directories. Continuous LLM episodes were not executed.", flush=True)
        sys.exit(0)

    from experiments.run_v5_cont2d import fanout as cont_fanout
    from shadow_crc.external import calibrate_aoi_shift_wcrc
    from shadow_crc.v4_core import calibrate_conformal_radii

    # Load exact locked calibration radii & compute WCRC curves on locked cal seeds 8200..8259
    v4_cont = json.loads((V4 / "ccfa_stage3_cont2d_120seeds.json").read_text())
    q_v4 = {int(k): float(v) for k, v in v4_cont[0]["q_radii_m"].items()}
    v5_cont_path = LOCKED / "v5_cont2d_locked_120seeds.json"
    if v5_cont_path.exists():
        v5_cont = json.loads(v5_cont_path.read_text())
        q_v5 = {int(k): float(v) for k, v in v5_cont[0]["q_radii_m"].items()}
    else:
        q_v5 = {0: 8.5, 1: 12.6, 2: 25.2, 3: 34.0, 4: 45.0}

    print("=== CALIBRATING WCRC CURVES FOR CONT-LLM (CAL 8200..8259) ===", flush=True)
    CAL_S = list(range(8200, 8260))
    tr4, tr5 = {}, {}
    for b_i, (dl_c, ls_c) in enumerate([(4, 0.0), (8, 0.0), (12, 0.3), (16, 0.5)]):
        c4 = cont_fanout([(dl_c, ls_c, "none", s, "CAL_CONT", q_v4, 0.0, None) for s in CAL_S], n_workers=8)
        c5 = cont_fanout([(dl_c, ls_c, "none", s, "V5_CAL", q_v5, 0.0, None) for s in CAL_S], n_workers=8)
        tr4[b_i] = [c["cal_trace"] for c in c4]
        tr5[b_i] = [c["cal_trace"] for c in c5]
    wcrc_v4 = calibrate_aoi_shift_wcrc(tr4, alpha=0.05)
    wcrc_v5 = calibrate_aoi_shift_wcrc(tr5, alpha=0.05, grid_steps=201)

    SEEDS = list(range(9700, 9716))   # 16 untouched locked continuous LLM seeds
    MODES = ["Baseline_Stale", "Concise_1Line_Append", "V4_InPlace_WCRC", "V5_InPlace_WCRC", "Oracle_ZeroDelay"]

    RERUN.mkdir(parents=True, exist_ok=True)
    out_path = RERUN / "v5_cont2d_llm_mlx.json"
    summaries, raw_rows = [], []
    for m_tag, snap, conc in runnable:
        print(f"\n=== V5 CONT2D LOCAL MLX [{m_tag}] | n={len(SEEDS)} LOCKED SEEDS ===", flush=True)
        with LocalMLXServer(str(snap), decode_concurrency=conc, prompt_concurrency=conc, prompt_cache_size=0,
                            log_path=RERUN / f"v5_cont_{m_tag}.server.log") as server:
            backend = LocalAuditedMLXBackend(server, f"cont_{m_tag}", snap)
            jobs = [(s, m) for s in SEEDS for m in MODES]
            sub = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [pool.submit(run_v5_cont_llm_ep, m_tag, s, m, q_v4, wcrc_v4, q_v5, wcrc_v5, backend)
                        for (s, m) in jobs]
                for f in concurrent.futures.as_completed(futs):
                    res = f.result()
                    sub.append(res); raw_rows.append(res)

            by_m = {m: sorted([r for r in sub if r["mode"] == m], key=lambda x: x["seed"]) for m in MODES}
            std_T = np.array([r["T"] for r in by_m["Baseline_Stale"]], dtype=float)
            std_tok = float(np.mean([r["prompt_tok_per_call"] for r in by_m["Baseline_Stale"]]))
            sm = {"model": m_tag, "n_seeds": len(SEEDS), "methods": {}}
            print(f"\n=== CONT2D-V5 LLM SUMMARY [{m_tag} | n={len(SEEDS)}] ===", flush=True)
            for m in MODES:
                rs = by_m[m]
                T = np.array([r["T"] for r in rs], dtype=float)
                dT = T - std_T
                ci = 1.96 * dT.std(ddof=1) / math.sqrt(len(dT))
                pv = paired_t_pvalue(dT) if m != "Baseline_Stale" else 1.0
                tok = float(np.mean([r["prompt_tok_per_call"] for r in rs]))
                dtok = (tok - std_tok) / max(1e-9, std_tok) * 100.0
                sv = float(np.mean([r["saved"] for r in rs])) * 100.0
                dup = float(np.mean([r["dup"] for r in rs]))
                sm["methods"][m] = {
                    "mean_T": float(T.mean()), "delta_T": float(dT.mean()), "ci95": float(ci), "p_raw": float(pv),
                    "prompt_tok": tok, "delta_tok_pct": dtok, "saved_pct": sv, "mean_dup": dup,
                }
                print(f"  {m:22s}: T={T.mean():5.1f} (dT={dT.mean():+6.2f}±{ci:4.1f}, p={pv:.4f}) | sv={sv:5.1f}% | tok={tok:5.1f}({dtok:+5.1f}%) | dup={dup:5.1f}", flush=True)
            summaries.append(sm)
            out_path.write_text(json.dumps({"summaries": summaries, "raw": raw_rows}, indent=2), encoding="utf-8")

    print(f"\n=== V5 CONT2D LLM COMPLETE in {time.perf_counter()-t0:.1f}s! ===", flush=True)
