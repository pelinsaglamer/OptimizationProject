"""GPU operating points from ML.ENERGY measurements.

Each (model, GPU type, #GPUs, max batch size) configuration is one *operating point*
with measured average power (W) and output throughput (tokens/s). In the MILP the
operating point plays the role of the "frequency level" in the original plan: it is
a real, measured power/throughput trade-off, and larger batches also need more
KV-cache memory (configurations that do not fit simply do not appear in the data).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "mlenergy"
OUT = ROOT / "data" / "processed" / "operating_points.csv"


def build_operating_points() -> pd.DataFrame:
    rows = []
    for f in sorted(RAW.glob("*.json")):
        d = json.loads(f.read_text())
        for c in d["configurations"]:
            rows.append(
                {
                    "model": d["model_id"],
                    "total_params_b": d["total_params_billions"],
                    "active_params_b": d["activated_params_billions"],
                    "precision": d["weight_precision"],
                    "gpu": c["gpu_model"],
                    "num_gpus": c["num_gpus"],
                    "max_batch": c["max_num_seqs"],
                    "power_w": c["avg_power_watts"],
                    "throughput_tok_s": c["output_throughput_tokens_per_sec"],
                    "energy_j_per_tok": c["energy_per_token_joules"],
                    "median_itl_ms": c["median_itl_ms"],
                    "p99_itl_ms": c["p99_itl_ms"],
                }
            )
    df = pd.DataFrame(rows).sort_values(["model", "gpu", "num_gpus", "max_batch"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    return df


if __name__ == "__main__":
    df = build_operating_points()
    print(df.groupby(["model", "gpu", "num_gpus"]).size().to_string())
    print(f"\n{len(df)} operating points -> {OUT.relative_to(ROOT)}")
