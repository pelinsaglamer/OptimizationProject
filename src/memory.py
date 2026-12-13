"""GPU memory model: weights + KV cache, validated against ML.ENERGY max batch sizes.

  weights  B_m   = params * 2 bytes (bfloat16)
  KV/token kappa = 2 (K and V) * layers * kv_heads * head_dim * 2 bytes
  feasible       B_m + batch * L * kappa <= g * Mem * eta

Architecture values: HuggingFace config.json of each model (Qwen/Qwen3-*).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

ARCH = {  # layers, kv_heads, head_dim, params (billions)
    "Qwen/Qwen3-8B": (36, 8, 128, 8.19),
    "Qwen/Qwen3-14B": (40, 8, 128, 14.8),
    "Qwen/Qwen3-32B": (64, 8, 128, 32.8),
}
GPU_MEM_GB = {"H100": 80.0, "B200": 180.0}
ETA = 0.9  # fraction of GPU memory vLLM may use (gpu_memory_utilization default)


def weights_gb(model: str) -> float:
    return ARCH[model][3] * 2


def kv_bytes_per_token(model: str) -> int:
    layers, kv, hd, _ = ARCH[model]
    return 2 * layers * kv * hd * 2


def kv_capacity_tokens(model: str, gpu: str, num_gpus: int) -> float:
    free = num_gpus * GPU_MEM_GB[gpu] * ETA - weights_gb(model)
    return max(free, 0.0) * 1e9 / kv_bytes_per_token(model)


def max_batch(model: str, gpu: str, num_gpus: int, seq_len: float) -> int:
    return int(kv_capacity_tokens(model, gpu, num_gpus) // seq_len)


def validation_table(gpu: str = "H100") -> pd.DataFrame:
    ops = pd.read_csv(ROOT / "data" / "processed" / "operating_points.csv")
    rows = []
    for (m, g), sub in ops[ops.gpu == gpu].groupby(["model", "num_gpus"]):
        if m not in ARCH:
            continue
        cap = kv_capacity_tokens(m, gpu, g)
        mb = sub.max_batch.max()
        rows.append({"model": m, "num_gpus": g, "weights_gb": weights_gb(m),
                     "kv_kib_per_token": kv_bytes_per_token(m) / 1024,
                     "kv_capacity_ktok": cap / 1e3, "measured_max_batch": mb,
                     "implied_tokens_per_seq": cap / mb})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    print(validation_table().round(1).to_string(index=False))
