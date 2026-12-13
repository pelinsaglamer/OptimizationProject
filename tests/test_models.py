"""Hand-checkable toy instances. Run: .venv/bin/python -m pytest tests  (or python tests/test_models.py)"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_milp import (Instance, InstanceV1, InstanceV2, InstanceV3, ModelSpec,  # noqa: E402
                        ModelV3, OpPoint, solve_v0, solve_v1, solve_v2, solve_v3)

# 1 GPU, P = 1000 W -> 1 kWh per active slot; throughput chosen so capacity = 10 tokens/slot
THR = 10 / 3600


def test_v0_shifts_to_clean_slot():
    # CI = [300, 100, 200]. Job A (10 tok) may run anywhere in [0,2] -> cleanest slot 1.
    # Job B (10 tok) must run in slot 0. Expected CO2 = (300 + 100) g = 0.4 kg.
    inst = Instance(work=np.array([10.0, 10.0]), release=np.array([0, 0]),
                    deadline=np.array([2, 0]), ci=np.array([300.0, 100.0, 200.0]),
                    power_w=1000, thr_tok_s=THR, n_gpus=1)
    sol = solve_v0(inst)
    assert sol.status == "Optimal"
    assert abs(sol.carbon_kg - 0.4) < 1e-6
    assert np.allclose(sol.active_gpus, [1, 1, 0])


def test_v0_integer_rounding_and_lp_bound():
    # 15 tokens in one slot needs 2 GPUs (integer) but 1.5 in the LP relaxation.
    inst = Instance(work=np.array([15.0]), release=np.array([0]), deadline=np.array([0]),
                    ci=np.array([100.0]), power_w=1000, thr_tok_s=THR, n_gpus=2)
    assert abs(solve_v0(inst).carbon_kg - 0.2) < 1e-6
    assert abs(solve_v0(inst, relax=True).carbon_kg - 0.15) < 1e-6


def test_v0_capacity_forces_spill():
    # 20 tokens, window [0,1], 1 GPU: must use both slots even though slot 0 is dirtier.
    inst = Instance(work=np.array([20.0]), release=np.array([0]), deadline=np.array([1]),
                    ci=np.array([500.0, 100.0]), power_w=1000, thr_tok_s=THR, n_gpus=1)
    assert abs(solve_v0(inst).carbon_kg - 0.6) < 1e-6


def _two_models():
    # small: 1 kWh/slot, quality 80; big: 2 kWh/slot, quality 90; both 10 tok/slot, 1 GPU
    return [ModelSpec("small", 1000, THR, 1, 80.0), ModelSpec("big", 2000, THR, 1, 90.0)]


def test_v1_picks_cheap_model_without_floor():
    inst = InstanceV1(np.array([10.0]), np.array([0]), np.array([0]), np.array([100.0]),
                      _two_models(), n_gpus=1, q_min=0.0)
    sol = solve_v1(inst)
    assert sol.choice[0] == 0 and abs(sol.carbon_kg - 0.1) < 1e-6


def test_v1_quality_floor_mixes_models():
    # Two equal jobs, floor 85 -> one job on each model: CO2 = (1 + 2) kWh * 100 g = 0.3 kg
    inst = InstanceV1(np.array([10.0, 10.0]), np.array([0, 0]), np.array([0, 0]),
                      np.array([100.0]), _two_models(), n_gpus=2, q_min=85.0)
    sol = solve_v1(inst)
    assert sorted(sol.choice.tolist()) == [0, 1]
    assert abs(sol.carbon_kg - 0.3) < 1e-6 and abs(sol.avg_quality - 85.0) < 1e-6


def test_v2_reduces_to_v1_without_idle_and_startup():
    args = (np.array([10.0, 10.0]), np.array([0, 0]), np.array([1, 0]),
            np.array([300.0, 100.0]), _two_models(), 2, 85.0)
    v1 = solve_v1(InstanceV1(*args))
    v2 = solve_v2(InstanceV2(*args, p_idle_w=0.0, start_h=0.0))
    assert abs(v1.carbon_kg - v2.carbon_kg) < 1e-6


def test_v2_idle_power_reduces_shifting_gain():
    # Job A must run in slot 0, job B may run in slot 0..2. CI = [300, 300, 100]. 2 GPUs warm.
    # No idle/start-up cost: B moves to slot 2 -> 300 + 100 g = 0.4 kg.
    # Idle 500 W, start-up 0.5 h. Options (hand-computed):
    #   stay in slot 0 on 2 GPUs                          : 2 * 300           = 600 g
    #   cold restart in slot 2 (needs 2 starts for 10 tok) : 300 + 2*100 + 100 = 600 g
    #   keep 1 GPU warm-idle through slot 1, run in slot 2 : 300 + 150 + 100   = 550 g  <- optimum
    small = [ModelSpec("small", 1000, THR, 1, 80.0)]
    base = (np.array([10.0, 10.0]), np.array([0, 0]), np.array([0, 2]),
            np.array([300.0, 300.0, 100.0]), small, 2, 0.0)
    free = solve_v2(InstanceV2(*base, p_idle_w=0.0, start_h=0.0))
    assert abs(free.carbon_kg - 0.4) < 1e-6
    costly = solve_v2(InstanceV2(*base, p_idle_w=500.0, start_h=0.5, k0=np.array([2.0])))
    assert abs(costly.carbon_kg - 0.55) < 1e-6
    assert np.allclose(costly.warm[0], [1, 1, 1])

def test_v3_single_point_equals_v2():
    args = (np.array([10.0, 10.0]), np.array([0, 0]), np.array([1, 0]),
            np.array([300.0, 100.0]))
    v2 = solve_v2(InstanceV2(*args, _two_models(), 2, 85.0, p_idle_w=50.0, start_h=0.25))
    m3 = [ModelV3("small", 1, 80.0, [OpPoint(1, 1000, THR)]),
          ModelV3("big", 1, 90.0, [OpPoint(1, 2000, THR)])]
    v3 = solve_v3(InstanceV3(*args, m3, 2, 85.0, p_idle_w=50.0, start_h=0.25))
    assert abs(v2.carbon_kg - v3.carbon_kg) < 1e-6


def _batch_model(mem_big=10.0):
    # low batch: 500 W, 5 tok/slot; high batch: 1000 W, 10 tok/slot (more efficient per token)
    return [ModelV3("m", 1, 80.0, [OpPoint(8, 500, THR / 2, 5.0),
                                   OpPoint(64, 1000, THR, mem_big)])]


def test_v3_low_load_uses_low_batch_point():
    # 5 tokens: the low-batch point serves it at 500 W -> 0.05 kg at CI 100
    inst = InstanceV3(np.array([5.0]), np.array([0]), np.array([0]), np.array([100.0]),
                      _batch_model(), 1, 0.0, p_idle_w=0.0, start_h=0.0)
    assert abs(solve_v3(inst).carbon_kg - 0.05) < 1e-6


def test_v3_memory_excludes_high_batch_point():
    # 10 tokens, 2 GPUs. High-batch point needs 100 GB > 80*0.9 -> must use 2 low-batch instances
    # (2 * 500 W) = same energy here, but the chosen points must all be batch 8.
    inst = InstanceV3(np.array([10.0]), np.array([0]), np.array([0]), np.array([100.0]),
                      _batch_model(mem_big=100.0), 2, 0.0, p_idle_w=0.0, start_h=0.0)
    sol = solve_v3(inst)
    assert ("m", 64) not in sol.batch_mix and abs(sol.batch_mix[("m", 8)] - 2) < 1e-6


def test_v3_power_cap_forces_shift():
    # 10 tokens in window [0,1]; CI = [100, 300]. Uncapped: 1 high-batch instance in slot 0.
    # Cap 600 W: only low-batch instances (500 W) allowed -> 5 tok per slot, split over both.
    base = (np.array([10.0]), np.array([0]), np.array([1]), np.array([100.0, 300.0]),
            _batch_model(), 1, 0.0)
    assert abs(solve_v3(InstanceV3(*base, p_idle_w=0.0, start_h=0.0)).carbon_kg - 0.1) < 1e-6
    capped = solve_v3(InstanceV3(*base, p_idle_w=0.0, start_h=0.0, p_cap_w=600.0))
    assert abs(capped.carbon_kg - (0.05 + 0.15)) < 1e-6


def test_fcfs_and_greedy_on_toy():
    from heuristics import fcfs, greedy_carbon
    # one model, 1 GPU, 10 tok/slot at 1000 W. Job A (10 tok) at slot 0 fixed; job B window [0,2].
    m = [ModelV3("m", 1, 80.0, [OpPoint(64, 1000, THR, 1.0)])]
    inst = InstanceV3(np.array([10.0, 10.0]), np.array([0, 0]), np.array([0, 2]),
                      np.array([300.0, 200.0, 100.0]), m, 2, 0.0, p_idle_w=0.0, start_h=0.0)
    assert abs(fcfs(inst).carbon_kg - 0.6) < 1e-9          # both in slot 0
    g = greedy_carbon(inst)
    assert g.feasible and abs(g.carbon_kg - 0.4) < 1e-9    # B moved to cleanest slot 2


def test_rolling_horizon_matches_milp_and_keeps_quality():
    from heuristics import rolling_horizon
    rng = np.random.default_rng(0)
    T = 12
    rel = np.repeat(np.arange(T), 2)
    dl = rel + np.tile([0, 4], T)
    work = rng.uniform(2, 8, size=2 * T)
    ci = np.concatenate([rng.uniform(100, 500, size=T), rng.uniform(100, 500, size=4)])
    inst = InstanceV3(work, rel, dl, ci, [
        ModelV3("small", 1, 80.0, [OpPoint(8, 500, THR / 2, 1.0), OpPoint(64, 1000, THR, 1.0)]),
        ModelV3("big", 1, 90.0, [OpPoint(8, 900, THR / 2, 1.0), OpPoint(64, 1800, THR, 1.0)])],
        4, 85.0, p_idle_w=50.0, start_h=0.1)
    full = solve_v3(inst, gap=1e-6)
    rh = rolling_horizon(inst, step=4, lookahead=4, gap=1e-6)
    assert rh.feasible and rh.avg_quality >= 85.0 - 1e-6
    assert full.carbon_kg <= rh.carbon_kg + 1e-6           # MILP is a lower bound on M3
    assert rh.carbon_kg <= 1.10 * full.carbon_kg           # and M3 is close on this toy


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
