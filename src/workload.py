"""Azure LLM Inference Trace 2024 -> hourly token demand.

The raw trace has one row per request (timestamp, context tokens, generated tokens).
We aggregate it to hourly totals; experiments later turn each hour's demand into a
batch job j with work W_j (output tokens), release r_j (that hour) and deadline
d_j = r_j + slack (slack is a scenario parameter, since the trace has no deadlines).

Output tokens are used as the unit of work because ML.ENERGY throughput is measured
in output tokens/s on a chat workload (prefill cost is included in those measurements).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "azure_trace" / "AzureLLMInferenceTrace_conv_1week.csv"
OUT = ROOT / "data" / "processed" / "azure_hourly.csv"


def build_hourly() -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(
        RAW,
        usecols=["TIMESTAMP", "ContextTokens", "GeneratedTokens"],
        chunksize=2_000_000,
    ):
        ts = pd.to_datetime(chunk["TIMESTAMP"], format="mixed")
        g = chunk.groupby(ts.dt.floor("h")).agg(
            requests=("GeneratedTokens", "size"),
            context_tokens=("ContextTokens", "sum"),
            output_tokens=("GeneratedTokens", "sum"),
        )
        parts.append(g)
    df = pd.concat(parts).groupby(level=0).sum()
    df.index.name = "hour"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT)
    return df


if __name__ == "__main__":
    df = build_hourly()
    print(df.describe().to_string())
    print(f"\n{df.index.min()} -> {df.index.max()}, {len(df)} hours -> {OUT.relative_to(ROOT)}")
