"""Download every raw dataset used in the paper into data/raw/.

Usage:
    python scripts/download_data.py            # everything
    python scripts/download_data.py mlenergy   # one source: azure | mlenergy | epias

Sources
-------
azure    : Azure LLM Inference Trace 2024 (1 week, conversation service), CC-BY.
           Stojkovic et al., "DynamoLLM", HPCA 2025.
mlenergy : ML.ENERGY Leaderboard measured energy/throughput per (model, GPU, batch size).
epias    : EPİAŞ Transparency Platform, hourly real-time generation by source.
           Needs a free account; credentials are read from .env (see .env.example).
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import date, datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

AZURE_URL = (
    "https://github.com/Azure/AzurePublicDataset/releases/download/"
    "dataset-llm-2024/AzureLLMInferenceTrace_conv_1week.csv"
)

MLENERGY_BASE = "https://raw.githubusercontent.com/ml-energy/leaderboard/master/public/data/models/"
MLENERGY_FILES = [
    "Qwen__Qwen3-8B__lm-arena-chat.json",
    "Qwen__Qwen3-14B__lm-arena-chat.json",
    "Qwen__Qwen3-32B__lm-arena-chat.json",
    "Qwen__Qwen3-30B-A3B-Instruct-2507__lm-arena-chat.json",
]

EPIAS_TGT_URL = "https://giris.epias.com.tr/cas/v1/tickets"
EPIAS_GEN_URL = (
    "https://seffaflik.epias.com.tr/electricity-service/v1/generation/data/realtime-generation"
)
EPIAS_YEAR = 2024  # same year as the Azure trace (12–18 May 2024)


def _download(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  exists, skipping: {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    print(f"  saved: {dest.relative_to(ROOT)}")


def download_azure() -> None:
    print("[azure] LLM inference trace 2024 (~1.1 GB)")
    _download(AZURE_URL, RAW / "azure_trace" / "AzureLLMInferenceTrace_conv_1week.csv")


def download_mlenergy() -> None:
    print("[mlenergy] measured energy/throughput")
    for name in MLENERGY_FILES:
        _download(MLENERGY_BASE + name, RAW / "mlenergy" / name)


def _load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


def _epias_tgt() -> str:
    _load_env()
    user, pw = os.environ.get("EPIAS_USERNAME"), os.environ.get("EPIAS_PASSWORD")
    if not user or not pw:
        sys.exit(
            "[epias] EPIAS_USERNAME / EPIAS_PASSWORD missing. "
            "Copy .env.example to .env and fill in your free EPİAŞ account."
        )
    r = requests.post(
        EPIAS_TGT_URL,
        data={"username": user, "password": pw},
        headers={"Accept": "text/plain"},
        timeout=60,
    )
    r.raise_for_status()
    return r.text.strip()


def download_epias(year: int = EPIAS_YEAR) -> None:
    print(f"[epias] hourly real-time generation by source, {year}")
    out_dir = RAW / "epias"
    out_dir.mkdir(parents=True, exist_ok=True)
    tgt = _epias_tgt()
    for month in range(1, 13):
        dest = out_dir / f"realtime_generation_{year}_{month:02d}.json"
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  exists, skipping: {dest.name}")
            continue
        start = datetime(year, month, 1)
        end_day = (date(year + (month == 12), month % 12 + 1, 1) - date.resolution)
        body = {
            "startDate": start.strftime("%Y-%m-%dT00:00:00+03:00"),
            "endDate": end_day.strftime("%Y-%m-%dT23:00:00+03:00"),
        }
        r = requests.post(
            EPIAS_GEN_URL,
            json=body,
            headers={"TGT": tgt, "Content-Type": "application/json"},
            timeout=120,
        )
        r.raise_for_status()
        dest.write_text(json.dumps(r.json(), ensure_ascii=False))
        print(f"  saved: {dest.name}")
        time.sleep(1)  # be polite to the API


SOURCES = {"azure": download_azure, "mlenergy": download_mlenergy, "epias": download_epias}

if __name__ == "__main__":
    selected = sys.argv[1:] or list(SOURCES)
    for s in selected:
        SOURCES[s]()
