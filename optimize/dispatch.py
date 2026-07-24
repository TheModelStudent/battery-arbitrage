"""
Layer 2 — dispatch optimizer.

You do NOT hand-code "charge at night". You declare the physics (capacity, power,
efficiency, the price each hour) and a solver returns the provably optimal
charge/discharge plan. The problem is linear, so HiGHS returns the global optimum
in milliseconds.

Linear program over hours t = 0..T-1:

  decision:  c[t] >= 0   grid energy bought to charge   (MWh, grid-side)
             d[t] >= 0   grid energy sold on discharge  (MWh, grid-side)
             s[t]        state of charge at end of hour  (MWh)

  maximize   Σ ( p[t]·d[t] − p[t]·c[t] )  −  λ·Σ ( c[t] + d[t] )
             └ arbitrage revenue ────────┘    └ optional throughput/wear cost ┘

  s.t.  s[t] = s[t-1] + η_ch·c[t] − d[t]/η_dis     storage balance (losses live here)
        0 ≤ s[t] ≤ E_cap                            never below empty / above full
        0 ≤ c[t] ≤ P_ch·Δt ,  0 ≤ d[t] ≤ P_dis·Δt   power limits
        s[T-1] ≥ s0                                  terminal SoC (see note)

Round-trip loss is automatic: to put 1 MWh on the grid you drain 1/η_dis from the
cell; to store 1 MWh you keep only η_ch of what you bought. So the battery only
cycles when the price spread beats its losses.

Careful-vs-careless choices baked in:
  * Terminal SoC ≥ s0 stops the optimizer emptying the battery at the horizon end
    to book a final sale it never refills — free money that would inflate results.
  * Simultaneous charge+discharge is never optimal at positive prices, so a pure
    LP suffices. `forbid_simultaneous=True` adds binaries (MILP) if you want to be
    belt-and-suspenders around negative prices.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pulp


@dataclass
class Battery:
    energy_capacity_mwh: float = 2.0
    power_charge_mw: float = 1.0
    power_discharge_mw: float = 1.0
    eff_charge: float = 0.95
    eff_discharge: float = 0.95
    throughput_cost_eur_per_mwh: float = 0.0
    dt_hours: float = 1.0

    @classmethod
    def from_config(cls, cfg: dict) -> "Battery":
        b = cfg["battery"]
        return cls(
            energy_capacity_mwh=b["energy_capacity_mwh"],
            power_charge_mw=b["power_charge_mw"], power_discharge_mw=b["power_discharge_mw"],
            eff_charge=b["eff_charge"], eff_discharge=b["eff_discharge"],
            throughput_cost_eur_per_mwh=b.get("throughput_cost_eur_per_mwh", 0.0),
        )


def _solver(name: str):
    name = (name or "").upper()
    if name == "HIGHS":
        for attempt in (lambda: pulp.HiGHS(msg=False), lambda: pulp.HiGHS_CMD(msg=False)):
            try:
                s = attempt()
                if s.available():
                    return s
            except Exception:
                pass
    return pulp.PULP_CBC_CMD(msg=False)  # bundled with PuLP, always available


def optimize_dispatch(prices, battery: Battery, s0: float | None = None,
                      terminal_soc: bool = True, terminal_floor: float | None = None,
                      forbid_simultaneous: bool = False, solver: str = "HiGHS") -> dict:
    """
    Optimal plan for the given price vector. `prices` is €/MWh per hour.

    terminal_floor: minimum SoC at the horizon end (MWh). This is the reserve you
    insist on returning to so the optimizer can't dump the battery at the last
    hour to book a sale it never refills. Defaults to s0 when terminal_soc=True.
    Pass an explicit floor (e.g. a fixed reserve) so down-days aren't forced to
    end exactly where they started.
    """
    p = np.asarray(prices, dtype=float)
    T = len(p)
    dt = battery.dt_hours
    Ecap, Pch, Pdis = battery.energy_capacity_mwh, battery.power_charge_mw, battery.power_discharge_mw
    ech, edis, lam = battery.eff_charge, battery.eff_discharge, battery.throughput_cost_eur_per_mwh
    s0 = 0.5 * Ecap if s0 is None else s0

    m = pulp.LpProblem("battery_arbitrage", pulp.LpMaximize)
    c = [pulp.LpVariable(f"c_{t}", lowBound=0, upBound=Pch * dt) for t in range(T)]
    d = [pulp.LpVariable(f"d_{t}", lowBound=0, upBound=Pdis * dt) for t in range(T)]
    s = [pulp.LpVariable(f"s_{t}", lowBound=0, upBound=Ecap) for t in range(T)]

    m += pulp.lpSum(p[t] * d[t] - p[t] * c[t] - lam * (c[t] + d[t]) for t in range(T))

    for t in range(T):
        prev = s0 if t == 0 else s[t - 1]
        m += s[t] == prev + ech * c[t] - d[t] / edis
    floor = terminal_floor if terminal_floor is not None else (s0 if terminal_soc else None)
    if floor is not None:
        m += s[T - 1] >= floor

    if forbid_simultaneous:  # MILP guard: at most one of charge/discharge active per hour
        for t in range(T):
            u = pulp.LpVariable(f"u_{t}", cat="Binary")
            m += c[t] <= Pch * dt * u
            m += d[t] <= Pdis * dt * (1 - u)

    m.solve(_solver(solver))

    cc = np.array([v.value() or 0.0 for v in c])
    dd = np.array([v.value() or 0.0 for v in d])
    ss = np.array([v.value() or 0.0 for v in s])
    profit = float(np.sum(p * dd - p * cc - lam * (cc + dd)))
    return {"status": pulp.LpStatus[m.status], "charge": cc, "discharge": dd,
            "soc": ss, "profit": profit, "prices": p, "s0": s0}


def settle(plan: dict, realized_prices, battery: Battery) -> float:
    """Realized profit of a FIXED plan against realized prices (settle-on-truth)."""
    p = np.asarray(realized_prices, dtype=float)
    cc, dd = plan["charge"], plan["discharge"]
    lam = battery.throughput_cost_eur_per_mwh
    return float(np.sum(p * dd - p * cc - lam * (cc + dd)))


def validate(plan: dict, battery: Battery, tol: float = 1e-6) -> list[str]:
    """Return a list of physical violations (empty = valid)."""
    cc, dd, ss = plan["charge"], plan["discharge"], plan["soc"]
    Ecap, Pch, Pdis = battery.energy_capacity_mwh, battery.power_charge_mw, battery.power_discharge_mw
    ech, edis, dt = battery.eff_charge, battery.eff_discharge, battery.dt_hours
    errs = []
    if (ss < -tol).any() or (ss > Ecap + tol).any():
        errs.append("SoC out of [0, E_cap]")
    if (cc > Pch * dt + tol).any() or (cc < -tol).any():
        errs.append("charge power limit violated")
    if (dd > Pdis * dt + tol).any() or (dd < -tol).any():
        errs.append("discharge power limit violated")
    if ((cc > tol) & (dd > tol)).any():
        errs.append("simultaneous charge and discharge")
    # storage-balance recurrence
    s_prev = plan["s0"]
    for t in range(len(cc)):
        expect = s_prev + ech * cc[t] - dd[t] / edis
        if abs(expect - ss[t]) > 1e-4:
            errs.append(f"storage balance broken at t={t}")
            break
        s_prev = ss[t]
    return errs
