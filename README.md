# SHADOW-CRC

Anonymous reproduction package for SHADOW-CRC, a receiver-side conformal shadow-rollout defense for cooperative search and rescue over a delayed broadcast. Locked Tables II–VI and Figures 1–5 are rebuilt from the JSON in `results/`. Rebuilding them does not simulate episodes and does not load model weights.

## Layout

| Path | Contents |
|---|---|
| `shadow_crc/` | V2 CRC, V4 grid core, V5 discrete and continuous cores, ContCoop2D environment |
| `shadow_crc/external.py` | `make_pts_with_radii`, plus explicit errors for helpers that were not in the released sources |
| `third_party/gosc/` | Upstream GOSC simulator used by the discrete episodes, under its own MIT license |
| `experiments/` | Locked V5 drivers (Phase A, ContCoop2D, Pareto/latency, two MLX drivers) |
| `results/` | Locked result JSON |
| `results/baselines_v4/` | Three V4 baselines used for the bit-level checks |
| `scripts/verify_tables.py` | Prints Tables II–VI and checks baselines |
| `scripts/generate_figures.py` | Writes Figures 1–5 |

## Check the locked tables and figures

Python 3.9 or later.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python scripts/verify_tables.py
.venv/bin/python scripts/generate_figures.py
```

`verify_tables.py` prints stored means, deltas, 95% intervals, risks, coverage, and p-values for Tables II–VI. It then checks, field by field, that GOSC standard on Phase A-1 and Phase A-2 and ContCoop2D `Baseline_Stale` match `results/baselines_v4/`.

`generate_figures.py` writes:

- `figs/fig1_motivation.png`
- `figs/fig2_architecture.png`
- `figs/fig3_locked_comparison.png`
- `figs/fig4_pareto_ablation.png`
- `figs/fig5_llm_cont2d.png`

## Re-running episodes

The V5 episode functions are the original bodies. Three helpers were not in the released sources, so the drivers raise `MissingComponentError` if those paths execute:

- `run_v4_ep` (discrete GOSC standard and V4 episodes)
- `calibrate_aoi_shift_wcrc`
- the audited MLX client (`LocalMLXServer`, `EpClient`, and the non-V5 LLM episode wrappers)

`make_pts_with_radii` is included. It follows `teammate_points` and attaches the discrete conformal radius, the same mate-point pattern as the continuous `(x, y, r_j)` construction. Fresh runs write under `results/rerun/` and do not replace the locked JSON.

## MLX weights

The two MLX drivers never read a hardcoded cache directory. A model runs only when a local directory is provided:

- `SHADOW_CRC_MODEL_QWEN3`
- `SHADOW_CRC_MODEL_LLAMA31`
- `SHADOW_CRC_MODEL_PHI4`
- or `--model-path TAG=DIR` (repeatable)

Tags are `qwen3_4b`, `llama31_8b`, and `phi4_14b`. With no local directory the driver prints a skip line and exits. Public checkpoints are the mlx-community 4-bit models `mlx-community/Qwen3-4B-Instruct-2507-4bit`, `mlx-community/Llama-3.1-8B-Instruct-4bit`, and `mlx-community/phi-4-4bit`. `mlx-lm` is optional and is only needed on Apple Silicon to serve those directories.

## License

This repository is MIT; see [LICENSE](LICENSE). That license covers everything except `third_party/gosc/`.

GOSC is included with attribution under its own MIT license, [third_party/gosc/LICENSE](third_party/gosc/LICENSE), copyright Farhad Rezazadeh, Hatim Chergui, Lingjia Liu, and Merouane Debbah. See [third_party/gosc/README.md](third_party/gosc/README.md). The simulator sources are vendored without upstream results, caches, or a `.git` directory.
