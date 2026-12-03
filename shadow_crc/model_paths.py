"""Resolve local MLX weight directories. Nothing is downloaded.

Weights are taken only from ``--model-path TAG=DIR`` or from the environment
variables below. A value that is not an existing directory is ignored, and the
caller skips that model. Public mlx-community ids are recorded so a local
checkout can be matched to the evaluated checkpoints; they are not fetched.
"""
import os
from pathlib import Path

PUBLIC_MLX_IDS = {
    "qwen3_4b": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "llama31_8b": "mlx-community/Llama-3.1-8B-Instruct-4bit",
    "phi4_14b": "mlx-community/phi-4-4bit",
}

ENV_BY_TAG = {
    "qwen3_4b": "SHADOW_CRC_MODEL_QWEN3",
    "llama31_8b": "SHADOW_CRC_MODEL_LLAMA31",
    "phi4_14b": "SHADOW_CRC_MODEL_PHI4",
}


def parse_model_path_args(argv):
    """Collect repeated ``--model-path TAG=DIR`` options. Unknown flags are left alone."""
    found = {}
    i = 0
    args = list(argv)
    while i < len(args):
        item = args[i]
        spec = None
        if item == "--model-path" and i + 1 < len(args):
            spec = args[i + 1]
            i += 2
        elif item.startswith("--model-path="):
            spec = item.split("=", 1)[1]
            i += 1
        else:
            i += 1
            continue
        if "=" not in spec:
            raise SystemExit("--model-path expects TAG=DIR")
        tag, directory = spec.split("=", 1)
        tag = tag.strip()
        if tag not in PUBLIC_MLX_IDS:
            known = ", ".join(sorted(PUBLIC_MLX_IDS))
            raise SystemExit(f"Unknown model tag {tag!r}. Expected one of: {known}")
        found[tag] = Path(directory).expanduser()
    return found


def resolve_model_dir(tag, cli_paths=None):
    """Return a local directory for ``tag``, or ``None`` when none is configured."""
    if tag not in PUBLIC_MLX_IDS:
        raise KeyError(tag)
    cli_paths = cli_paths or {}
    if tag in cli_paths:
        path = Path(cli_paths[tag])
    else:
        raw = os.environ.get(ENV_BY_TAG[tag], "").strip()
        path = Path(raw).expanduser() if raw else None
    if path is not None and path.is_dir():
        return path
    return None
