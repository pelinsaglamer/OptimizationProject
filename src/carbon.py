"""EPİAŞ hourly generation by source -> hourly grid carbon intensity CI_t (gCO2/kWh).

CI_t = sum_s gen_{s,t} * EF_s / sum_s gen_{s,t}

* gen_{s,t}: EPİAŞ real-time generation (MWh) of source s in hour t, local time (UTC+3).
* EF_s: lifecycle emission factor from data/emission_factors.csv.
* Net imports/exports are excluded from both sums (their carbon content is unknown).
* Limitation: EPİAŞ real-time generation covers licensed plants; unlicensed
  (distributed, mostly rooftop solar) generation is not included, so CI_t is likely
  slightly overestimated in sunny hours.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "epias"
EF_FILE = ROOT / "data" / "emission_factors.csv"
OUT = ROOT / "data" / "processed" / "carbon_intensity_2024.csv"

# EPİAŞ field -> emission-factor category
FIELD_TO_SOURCE = {
    "naturalGas": "natural_gas",
    "lng": "natural_gas",
    "lignite": "lignite",
    "importCoal": "coal",
    "blackCoal": "coal",
    "asphaltiteCoal": "coal",
    "fueloil": "oil",
    "naphta": "oil",
    "dammedHydro": "hydro",
    "river": "hydro",
    "wind": "wind",
    "sun": "solar",
    "geothermal": "geothermal",
    "biomass": "biomass",
    "wasteheat": "waste_heat",
}


def load_generation() -> pd.DataFrame:
    rows = []
    for f in sorted(RAW.glob("realtime_generation_*.json")):
        rows.extend(json.loads(f.read_text())["items"])
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["date"])
    df = df.set_index("time").sort_index()
    df = df[~df.index.duplicated()]
    return df[list(FIELD_TO_SOURCE)].fillna(0.0).clip(lower=0.0)


def build_carbon_intensity() -> pd.DataFrame:
    gen = load_generation()
    ef = pd.read_csv(EF_FILE).set_index("source")["gco2_per_kwh"]
    by_source = gen.T.groupby(FIELD_TO_SOURCE).sum().T  # MWh per category
    emissions = by_source.mul(ef[by_source.columns], axis=1).sum(axis=1)  # MWh*g/kWh
    total = by_source.sum(axis=1)
    out = by_source.add_prefix("gen_mwh_")
    out["total_mwh"] = total
    out["ci_gco2_per_kwh"] = emissions / total
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT)
    return out


if __name__ == "__main__":
    ci = build_carbon_intensity()
    s = ci["ci_gco2_per_kwh"]
    expected = pd.date_range(s.index.min(), s.index.max(), freq="h")
    print(f"{len(s)} hours ({len(expected) - len(s)} missing), {s.index.min()} -> {s.index.max()}")
    print(s.describe().round(1).to_string())
    print("\nMean CI by hour of day:")
    print(s.groupby(s.index.hour).mean().round(0).to_string())
    print("\nMean CI by month:")
    print(s.groupby(s.index.month).mean().round(0).to_string())
    wk = s["2024-05-12 03:00":"2024-05-19 02:00"]
    print(f"\nTrace week (12-18 May, local): min {wk.min():.0f}, max {wk.max():.0f}, "
          f"max/min = {wk.max() / wk.min():.2f}")
    print(f"-> {OUT.relative_to(ROOT)}")
