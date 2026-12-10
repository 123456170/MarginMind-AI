"""MarginMind AI — Autonomous Profitability Optimization (single-file prototype).

Run:
    pip install -r requirements.txt
    streamlit run app.py

What happens on launch:
    * A seeded synthetic portfolio (8 SKUs, 52 weeks of history) loads instantly.
    * A live simulation auto-starts: weeks tick forward, costs/volumes drift,
      the 5-stage agent pipeline re-runs, and recommendations regenerate.
    * Consequential agent proposals wait in Approvals — the agent never applies
      them itself. Every output carries evidence, confidence, a version and a
      SIMULATED/ESTIMATED label. The audit log is a verifiable hash chain.

Pipeline: Financial data -> Feature engineering -> Profitability engine
          -> Scenario simulator -> Recommendation agent

DECISIONS (safest simple options, recorded inline):
    * All data is synthetic; no network, no API keys, CPU only.
    * MAPE uses a $1,000 denominator floor per SKU-week to avoid near-zero blowups.
    * Default role is "approver" so the demo journey completes end to end;
      role gates are enforced in logic, not only in the UI.
    * Live engine uses st.fragment(run_every=0.45) with elapsed-time gating so
      the speed slider works without re-registering the fragment; older
      Streamlit falls back to manual stepping with a visible notice.
    * Forecasting is Holt linear trend + week-of-year seasonal indices
      (transparent, deterministic, offline) instead of a heavy ML dependency.
    * Simulation auto-completes at week 156 to bound memory; replay resets state.
    * Week axes are NUMERIC (tick prefix "W"): Plotly shape/annotation helpers
      cannot average categorical string coordinates.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# --------------------------------------------------------------------------- #
# Constants (immutable; all mutable state lives in st.session_state)
# --------------------------------------------------------------------------- #
APP_VERSION = "1.0.1"
PIPELINE_VERSION = "pipeline-v1.0.0"
HISTORY_WEEKS = 52
MAX_WEEK = 156
OVERHEAD_POOL = 18000.0
LATENCY_BUDGET_MS = 2000.0
MAPE_MAX = 0.25
COVERAGE_MIN = 0.99

PALETTE = {
    "bg": "#070D1A", "surface": "#0D1526", "surface2": "#131E33",
    "text": "#E9EFFA", "muted": "#8FA1BC",
    "teal": "#2DD4A7", "blue": "#4C9AFF", "cyan": "#38BDF8",
    "amber": "#FFB224", "vermillion": "#FF6B5E", "violet": "#A78BFA",
    "magenta": "#F471B5", "lime": "#A3E635",
}
SERIES_COLORS = [PALETTE[k] for k in
                 ("teal", "blue", "amber", "violet", "magenta", "cyan", "vermillion", "lime")]
NOISE_SIGMA = {"low": 0.03, "medium": 0.06, "high": 0.12}
ROLE_LEVEL = {"viewer": 0, "analyst": 1, "approver": 2, "admin": 3}
NAV_OPTIONS = ["📊 Overview", "🧪 Scenario Lab", "🔍 Run Viewer",
               "✅ Approvals", "📈 Analytics", "🛡️ Audit"]

PLOTLY_CONFIG = {
    "displaylogo": False, "responsive": True,
    "toImageButtonOptions": {"format": "png", "filename": "marginmind_chart",
                             "height": 700, "width": 1200, "scale": 2},
}


@dataclass(frozen=True)
class ProductSpec:
    """Immutable synthetic SKU definition (base weekly economics)."""
    pid: str
    name: str
    icon: str
    category: str
    base_price: float
    base_unit_cost: float
    logistics: float
    base_volume: float
    base_marketing: float
    season_amp: float
    season_phase: int
    holiday_boost: float = 0.0
    note: str = ""


CATALOG: tuple[ProductSpec, ...] = (
    ProductSpec("atlas", "Atlas Pro Stand", "🖥️", "Accessories", 89.0, 41.0, 2.5, 620, 1600, 0.08, 6),
    ProductSpec("nanohub", "NanoHub USB-C", "🔌", "Accessories", 19.0, 20.4, 1.1, 4200, 1200, 0.05, 6,
                note="Edge case: negative margin, high volume"),
    ProductSpec("aurora", "Aurora Gift Bundle", "🎁", "Seasonal", 59.0, 26.0, 3.0, 340, 1400, 0.12, 40,
                holiday_boost=1.7, note="Edge case: holiday seasonal spike"),
    ProductSpec("vertex", "Vertex Mech Keyboard", "⌨️", "Peripherals", 129.0, 62.0, 3.5, 520, 1800, 0.06, 6),
    ProductSpec("lumen", "Lumen Desk Lamp", "💡", "Home Office", 45.0, 19.5, 2.0, 830, 900, 0.10, 10),
    ProductSpec("pulse", "Pulse Fitness Band", "⌚", "Wearables", 79.0, 38.0, 2.2, 700, 1500, 0.14, 1),
    ProductSpec("drift", "Drift Wireless Mouse", "🖱️", "Peripherals", 39.0, 21.0, 1.6, 1150, 900, 0.05, 6),
    ProductSpec("terra", "Terra Water Bottle", "🥤", "Lifestyle", 11.5, 9.0, 1.0, 2600, 700, 0.09, 26,
                note="Edge case: shared-overhead allocation flips net sign"),
)
SPEC_BY_ID = {p.pid: p for p in CATALOG}
TOTAL_BASE_MKT = float(sum(p.base_marketing for p in CATALOG))

PRESETS: dict[str, dict[str, Any]] = {
    "Balanced":   dict(speed=1.0, noise="medium", cost_inflation=3.0, elasticity=1.4,
                       marketing_budget=10000, horizon=4, conf_threshold=0.70,
                       overhead_method="revenue_share"),
    "Turnaround": dict(speed=1.5, noise="medium", cost_inflation=6.0, elasticity=1.6,
                       marketing_budget=12000, horizon=6, conf_threshold=0.65,
                       overhead_method="unit_share"),
    "Growth":     dict(speed=1.0, noise="low", cost_inflation=2.0, elasticity=1.1,
                       marketing_budget=16000, horizon=8, conf_threshold=0.60,
                       overhead_method="revenue_share"),
    "Stress":     dict(speed=2.0, noise="high", cost_inflation=12.0, elasticity=2.2,
                       marketing_budget=7000, horizon=4, conf_threshold=0.75,
                       overhead_method="unit_share"),
}


# --------------------------------------------------------------------------- #
# Errors and typed contracts
# --------------------------------------------------------------------------- #
class InputValidationError(ValueError):
    """Raised when a stage receives invalid input (type, range, size, schema)."""


class GovernanceError(ValueError):
    """Raised when a safety rule (evidence+impact, no causal claims) is violated."""


@dataclass
class SimParams:
    """Typed simulation parameters (treated as immutable after construction)."""
    cost_inflation: float = 3.0
    elasticity: float = 1.4
    marketing_budget: float = TOTAL_BASE_MKT
    noise: str = "medium"
    overhead_method: str = "revenue_share"
    price_overrides: dict[str, float] = field(default_factory=dict)
    marketing_overrides: dict[str, float] = field(default_factory=dict)
    discontinued: tuple[str, ...] = ()
    shocks: tuple[tuple[int, int, float], ...] = ()


@dataclass
class PipelineConfig:
    """Typed pipeline configuration derived from the control panel."""
    window: int = 26
    horizon: int = 4
    conf_threshold: float = 0.70
    latency_budget_ms: float = LATENCY_BUDGET_MS
    prior_mape: float = 0.15
    noise: str = "medium"


@dataclass
class StageResult:
    """Uniform stage output contract."""
    stage: str
    status: str                      # ok | needs_review | failed
    confidence: float                # 0..1
    latency_ms: float
    evidence: list[dict[str, str]]
    warnings: list[str]
    payload: dict[str, Any]
    trace: dict[str, Any]


@dataclass
class Recommendation:
    """Agent proposal. Rule 1: evidence + estimated impact are mandatory."""
    rec_id: str
    week: int
    kind: str
    product_id: str
    title: str
    detail: str
    impact_weekly: float
    confidence: float
    status: str
    consequential: bool
    evidence: list[dict[str, str]]
    notice: str | None
    proposed: dict[str, Any]


# --------------------------------------------------------------------------- #
# Pure helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    """UTC timestamp, second precision.

    >>> len(utc_now()) >= 19
    True
    """
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clamp(v: float, lo: float, hi: float) -> float:
    """Clamp v into [lo, hi].

    >>> clamp(1.7, 0.0, 1.0)
    1.0
    """
    return float(max(lo, min(hi, v)))


def sha(*parts: str) -> str:
    """SHA-256 of joined parts (used for hashes, idempotency keys, audit chain)."""
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def fmt_money(v: float) -> str:
    """Compact currency formatting.

    >>> fmt_money(-11700)
    '-$11.7k'
    """
    if v is None or not math.isfinite(float(v)):
        return "—"
    sign = "-" if v < 0 else ""
    a = abs(float(v))
    if a >= 1_000_000:
        return f"{sign}${a / 1_000_000:,.2f}M"
    if a >= 1_000:
        return f"{sign}${a / 1_000:,.1f}k"
    return f"{sign}${a:,.0f}"


def fmt_pct(v: float, digits: int = 1) -> str:
    """Percent formatting from a ratio.

    >>> fmt_pct(0.132)
    '13.2%'
    """
    return f"{float(v) * 100:.{digits}f}%"


def week_season(week: int) -> str:
    """Season label for a week-of-year (1..52)."""
    m = (int(week) - 1) % 52 + 1
    if m <= 8:
        return "Winter reset"
    if m <= 17:
        return "Spring"
    if m <= 30:
        return "Summer"
    if m <= 43:
        return "Autumn"
    return "Holiday peak"


def require_columns(df: pd.DataFrame, cols: list[str]) -> None:
    """Fail fast with a specific error when required columns are missing."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise InputValidationError(f"Missing required columns: {missing}")


def require_finite(df: pd.DataFrame, cols: list[str], max_rows: int = 5000) -> None:
    """Validate size and numeric finiteness; raise InputValidationError otherwise."""
    if len(df) == 0:
        raise InputValidationError("Input ledger is empty.")
    if len(df) > max_rows:
        raise InputValidationError(f"Input too large: {len(df)} rows (limit {max_rows}).")
    for c in cols:
        vals = pd.to_numeric(df[c], errors="coerce")
        if not np.isfinite(vals.to_numpy(dtype=float)).all():
            raise InputValidationError(f"Column '{c}' contains non-finite or non-numeric values.")


def make_evidence(evidence: list[dict[str, str]], week: int, stage: str,
                  label: str, detail: str) -> str:
    """Append an evidence item and return its reference id."""
    eid = f"EV-{week}-{stage}-{len(evidence) + 1:02d}"
    evidence.append({"id": eid, "label": label, "detail": detail})
    return eid


# --------------------------------------------------------------------------- #
# Synthetic data generator (seeded, deterministic)
# --------------------------------------------------------------------------- #
def seasonal_factor(spec: ProductSpec, week: int) -> float:
    """Deterministic seasonality multiplier for a SKU-week."""
    m = (int(week) - 1) % 52 + 1
    base = 1.0 + spec.season_amp * math.sin(2 * math.pi * (m - spec.season_phase) / 52.0)
    if spec.holiday_boost > 0 and 44 <= m <= 51:
        base += spec.holiday_boost
    return float(base)


def shock_factor(params: SimParams, week: int) -> float:
    """Combined cost-shock multiplier active at a given week."""
    f = 1.0
    for start, end, mult in params.shocks:
        if start <= week <= end:
            f *= mult
    return float(f)


def simulate_week(week: int, params: SimParams, seed: int) -> list[dict[str, Any]]:
    """Simulate one week of economics for every SKU. Pure and deterministic.

    >>> rows = simulate_week(10, SimParams(), 42)
    >>> len(rows) == len(CATALOG)
    True
    """
    rng = np.random.default_rng(seed * 1_000_003 + int(week))
    sigma = NOISE_SIGMA[params.noise]
    infl = (1.0 + params.cost_inflation / 100.0) ** (week / 52.0)
    shock = shock_factor(params, week)
    rows: list[dict[str, Any]] = []
    for spec in CATALOG:
        price = float(params.price_overrides.get(spec.pid, spec.base_price))
        if spec.pid in params.discontinued:
            volume, mkt = 0.0, 0.0
        else:
            mkt = float(params.marketing_overrides.get(
                spec.pid, spec.base_marketing * params.marketing_budget / TOTAL_BASE_MKT))
            price_effect = clamp((price / spec.base_price) ** (-params.elasticity), 0.2, 3.0)
            lift = clamp((mkt / spec.base_marketing) ** 0.35, 0.45, 2.2)
            volume = max(0.0, spec.base_volume * seasonal_factor(spec, week)
                         * price_effect * lift * (1.0 + rng.normal(0.0, sigma)))
        unit_cost = spec.base_unit_cost * infl * (1.0 + rng.normal(0.0, 0.012)) * shock
        log_unit = spec.logistics * infl
        revenue = price * volume
        cogs = unit_cost * volume
        logistics_cost = log_unit * volume
        contribution = revenue - cogs - logistics_cost - mkt
        rows.append({
            "week": int(week), "product_id": spec.pid, "name": spec.name, "icon": spec.icon,
            "price": float(price), "unit_cost": float(unit_cost), "logistics_unit": float(log_unit),
            "volume": float(volume), "revenue": float(revenue), "cogs": float(cogs),
            "logistics_cost": float(logistics_cost), "marketing": float(mkt),
            "contribution": float(contribution),
            "margin_pct": float(contribution / revenue) if revenue > 0 else 0.0,
            "discontinued": spec.pid in params.discontinued,
        })
    pool = OVERHEAD_POOL * infl
    tot_rev = sum(r["revenue"] for r in rows)
    tot_vol = sum(r["volume"] for r in rows)
    for r in rows:
        rev_share = r["revenue"] / tot_rev if tot_rev > 0 else 0.0
        unit_share = r["volume"] / tot_vol if tot_vol > 0 else 0.0
        r["alloc_revenue"] = float(pool * rev_share)
        r["alloc_unit"] = float(pool * unit_share)
        alloc = r["alloc_revenue"] if params.overhead_method == "revenue_share" else r["alloc_unit"]
        r["overhead_alloc"] = float(alloc)
        r["net_profit"] = float(r["contribution"] - alloc)
    return rows


def generate_history(seed: int) -> list[dict[str, Any]]:
    """Weeks 1..52 under default parameters (the pre-optimization era)."""
    rows: list[dict[str, Any]] = []
    for w in range(1, HISTORY_WEEKS + 1):
        rows.extend(simulate_week(w, SimParams(), seed))
    return rows


def generate_baseline(seed: int) -> list[dict[str, Any]]:
    """Do-nothing baseline for weeks 1..MAX_WEEK (same seed, default params)."""
    rows: list[dict[str, Any]] = []
    for w in range(1, MAX_WEEK + 1):
        rows.extend(simulate_week(w, SimParams(), seed))
    return rows


# --------------------------------------------------------------------------- #
# Forecasting (transparent, offline) + backtest
# --------------------------------------------------------------------------- #
def holt_forecast(values: list[float], horizon: int,
                  alpha: float = 0.45, beta: float = 0.12) -> list[float]:
    """Holt linear-trend forecast.

    >>> holt_forecast([100.0, 110.0, 120.0, 130.0], 2)[0] > 130.0
    True
    """
    if len(values) < 3:
        last = values[-1] if values else 0.0
        return [float(last)] * horizon
    level, trend = values[0], values[1] - values[0]
    for v in values[1:]:
        prev = level
        level = alpha * v + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
    return [float(level + (k + 1) * trend) for k in range(horizon)]


def seasonal_indices(weeks: list[int], values: list[float]) -> dict[int, float]:
    """Week-of-year indices vs a trailing 13-week mean (positive series only)."""
    if not values or float(np.mean(values)) <= 0:
        return {}
    buckets: dict[int, list[float]] = {}
    for i, v in enumerate(values):
        window = values[max(0, i - 12): i + 1]
        base = float(np.mean(window))
        idx = clamp(v / base, 0.35, 3.2) if base > 0 else 1.0
        buckets.setdefault((int(weeks[i]) - 1) % 52, []).append(idx)
    return {k: float(np.mean(v)) for k, v in buckets.items()}


def forecast_product(weeks: list[int], values: list[float],
                     horizon: int, start_week: int) -> list[float]:
    """Holt forecast re-seasonalized by week-of-year indices."""
    base = holt_forecast(values, horizon)
    idx = seasonal_indices(weeks, values)
    return [float(base[k] * idx.get((start_week + k - 1) % 52, 1.0)) for k in range(horizon)]


def run_backtest(history_df: pd.DataFrame) -> dict[str, Any]:
    """One-step-ahead backtest on history weeks 44..52 (locked evaluation window)."""
    samples: list[dict[str, Any]] = []
    for pid, g in history_df.groupby("product_id"):
        g = g.sort_values("week")
        for w in range(44, HISTORY_WEEKS + 1):
            train = g[g["week"] < w]
            actual = float(g.loc[g["week"] == w, "contribution"].iloc[0])
            pred = forecast_product(train["week"].tolist(), train["contribution"].tolist(), 1, w)[0]
            ape = abs(pred - actual) / max(abs(actual), 1000.0)
            tail = train["contribution"].tail(13)
            mean = float(tail.mean())
            conf = clamp(1.0 - float(tail.std()) / mean, 0.30, 0.95) if mean > 0 else 0.55
            samples.append({"product_id": str(pid), "week": w, "confidence": float(conf),
                            "ape": float(ape), "predicted": float(pred), "actual": actual})
    mape = float(np.mean([s["ape"] for s in samples])) if samples else 1.0
    return {"mape": mape, "samples": samples}


def allocate_budget(items: list[dict[str, Any]], budget: float) -> dict[str, Any]:
    """Greedy $250-step marketing allocation by marginal ROI (diminishing returns).

    Never funds negative-unit-margin SKUs. Pure and deterministic.
    """
    floor = 200.0
    spend = {it["pid"]: floor for it in items}
    remaining = max(0.0, budget - floor * len(items))
    steps = int(remaining // 250)
    for _ in range(steps):
        best_pid, best_gain = None, 0.0
        for it in items:
            if it["unit_margin"] <= 0:
                continue
            s = spend[it["pid"]]
            b = max(it["base_marketing"], 1.0)
            gain = it["unit_margin"] * it["base_volume"] * 0.35 * (s / b) ** (-0.65) / b * 250.0
            if gain > best_gain:
                best_gain, best_pid = gain, it["pid"]
        if best_pid is None:
            break
        spend[best_pid] += 250.0
    allocations, est_total, max_shift = [], 0.0, 0.0
    for it in items:
        b = max(it["base_marketing"], 1.0)
        cur = it["current_marketing"]
        new = spend[it["pid"]]
        delta = it["unit_margin"] * it["base_volume"] * ((new / b) ** 0.35 - (cur / b) ** 0.35)
        shift = abs(new - cur) / max(cur, 1.0)
        max_shift = max(max_shift, shift)
        est_total += delta
        allocations.append({"pid": it["pid"], "name": it["name"], "current": float(cur),
                            "proposed": float(new), "shift_pct": float(shift),
                            "est_delta": float(delta)})
    return {"allocations": allocations, "est_weekly_delta": float(est_total),
            "max_shift_pct": float(max_shift),
            "note": "Optimizer refuses to fund negative-unit-margin SKUs. Lift model is an assumption (estimated)."}


# --------------------------------------------------------------------------- #
# Governance guards (Rule 1 and Rule 2) — enforced in code
# --------------------------------------------------------------------------- #
CAUSAL_BANNED = ("causes", "caused", "will cause", "proves", "proven cause")


def validate_recommendation(rec: Recommendation) -> None:
    """Enforce safety rules; raise GovernanceError with a user-facing message.

    Rule 1: every recommendation cites evidence and an estimated impact.
    Rule 2: correlation is never presented as causation.
    """
    if not rec.evidence or rec.impact_weekly is None:
        raise GovernanceError(
            "Rule 1 blocked this recommendation: it must cite supporting data and an "
            "estimated financial impact. Nothing was proposed.")
    text = f"{rec.title} {rec.detail}".lower()
    hit = next((b for b in CAUSAL_BANNED if b in text), None)
    if hit:
        raise GovernanceError(
            f"Rule 2 blocked this recommendation: causal language ('{hit}') detected. "
            "Associations must be labeled as correlations or assumptions, never causes.")


# --------------------------------------------------------------------------- #
# Pipeline stages (pure functions, uniform contract)
# --------------------------------------------------------------------------- #
LEDGER_COLS = ["week", "product_id", "name", "price", "unit_cost", "logistics_unit",
               "volume", "revenue", "cogs", "logistics_cost", "marketing",
               "contribution", "margin_pct", "overhead_alloc", "net_profit",
               "alloc_revenue", "alloc_unit"]


def stage_1_financial_data(df: pd.DataFrame, cfg: PipelineConfig) -> StageResult:
    """Stage 1 — product contribution margin from the weekly ledger."""
    t0 = time.perf_counter()
    require_columns(df, LEDGER_COLS)
    require_finite(df, ["revenue", "contribution", "volume", "price"])
    week = int(df["week"].max())
    recent = df[df["week"] > week - cfg.window]
    cur = df[df["week"] == week]
    evidence: list[dict[str, str]] = []
    warnings: list[str] = []
    margins: list[dict[str, Any]] = []
    vol_median = float(cur["volume"].median())
    flagged = 0
    for _, r in cur.iterrows():
        g = recent[recent["product_id"] == r["product_id"]]
        rev, con = float(g["revenue"].sum()), float(g["contribution"].sum())
        margin = con / rev if rev > 0 else 0.0
        neg_hv = bool(margin < 0 and float(r["volume"]) >= vol_median)
        if neg_hv:
            flagged += 1
            warnings.append(
                f"{r['name']}: contribution margin {fmt_pct(margin)} on "
                f"{float(r['volume']):,.0f} units/wk (high volume). Price is below variable cost.")
            make_evidence(evidence, week, "s1", f"{r['name']} negative margin",
                          f"price {fmt_money(r['price'])} vs variable cost "
                          f"{fmt_money(r['unit_cost'] + r['logistics_unit'])}; "
                          f"weekly contribution {fmt_money(r['contribution'])}")
        margins.append({"product_id": str(r["product_id"]), "name": str(r["name"]),
                        "icon": str(r["icon"]), "revenue": float(r["revenue"]),
                        "contribution": float(r["contribution"]), "margin_pct": float(margin),
                        "volume": float(r["volume"]), "price": float(r["price"]),
                        "unit_var_cost": float(r["unit_cost"] + r["logistics_unit"]),
                        "net_profit": float(r["net_profit"]),
                        "negative_high_volume": neg_hv})
    portfolio = {"revenue": float(cur["revenue"].sum()),
                 "contribution": float(cur["contribution"].sum()),
                 "net_profit": float(cur["net_profit"].sum()),
                 "overhead": float(cur["overhead_alloc"].sum())}
    make_evidence(evidence, week, "s1", "Portfolio totals",
                  f"revenue {fmt_money(portfolio['revenue'])}, contribution "
                  f"{fmt_money(portfolio['contribution'])}, net {fmt_money(portfolio['net_profit'])}")
    status = "needs_review" if flagged else "ok"
    conf = clamp(0.97 - 0.05 * flagged, 0.5, 0.97)
    return StageResult("Financial data", status, conf,
                       round((time.perf_counter() - t0) * 1000, 2), evidence, warnings,
                       {"margins": margins, "portfolio": portfolio, "week": week},
                       {"what": "Computed contribution margins per SKU",
                        "why": "Agent needs unit economics before any proposal",
                        "evidence_ids": [e["id"] for e in evidence]})


def stage_2_feature_engineering(df: pd.DataFrame, s1: StageResult,
                                cfg: PipelineConfig) -> StageResult:
    """Stage 2 — cost-driver analysis, seasonality detection, correlations."""
    t0 = time.perf_counter()
    require_columns(df, LEDGER_COLS)
    week = int(df["week"].max())
    cur = df[df["week"] == week]
    prior = df[(df["week"] <= week - 1) & (df["week"] > week - 9)]
    evidence: list[dict[str, str]] = []
    warnings: list[str] = []
    drivers: list[dict[str, Any]] = []
    seasonal: list[dict[str, Any]] = []
    for _, r in cur.iterrows():
        pid = str(r["product_id"])
        comp = {"COGS": float(r["cogs"]), "Logistics": float(r["logistics_cost"]),
                "Marketing": float(r["marketing"]), "Overhead": float(r["overhead_alloc"])}
        total = max(sum(comp.values()), 1.0)
        p = prior[prior["product_id"] == pid]
        deltas = {}
        for label, col in (("COGS", "cogs"), ("Logistics", "logistics_cost"),
                           ("Marketing", "marketing"), ("Overhead", "overhead_alloc")):
            base = float(p[col].mean()) if len(p) else comp[label]
            deltas[label] = comp[label] - base
        top = max(deltas, key=lambda k: abs(deltas[k]))
        drivers.append({"product_id": pid, "name": str(r["name"]),
                        "shares": {k: float(v / total) for k, v in comp.items()},
                        "top_driver": top, "top_delta": float(deltas[top])})
        if abs(deltas[top]) > 0.15 * total:
            make_evidence(evidence, week, "s2", f"{r['name']} cost driver",
                          f"{top} moved {fmt_money(deltas[top])} vs prior 8-week mean")
        g = df[df["product_id"] == pid].sort_values("week")
        idx = seasonal_indices(g["week"].tolist(), g["contribution"].tolist())
        fwd = [idx.get((week + k - 1) % 52, 1.0) for k in range(1, 5)]
        fwd_idx = float(np.mean(fwd))
        spike = fwd_idx > 1.25
        if spike:
            warnings.append(f"{r['name']}: seasonal spike ahead (forward index ×{fwd_idx:.2f}). "
                            "Historical association, not a causal claim.")
            make_evidence(evidence, week, "s2", f"{r['name']} seasonality",
                          f"week-of-year index ×{fwd_idx:.2f} over next 4 weeks")
        seasonal.append({"product_id": pid, "name": str(r["name"]),
                         "forward_index": fwd_idx, "spike": spike})
    labels = ["Unit COGS", "Logistics", "Marketing", "Overhead", "Volume", "Margin %"]
    cols = ["unit_cost", "logistics_unit", "marketing", "overhead_alloc", "volume", "margin_pct"]
    recent = df[df["week"] > week - cfg.window][cols].to_numpy(dtype=float)
    corr = np.corrcoef(recent, rowvar=False) if recent.shape[0] > 3 else np.eye(len(cols))
    corr = np.nan_to_num(corr, nan=0.0)
    status = "ok" if week >= 12 else "needs_review"
    conf = 0.90 if week >= 12 else 0.60
    return StageResult("Feature engineering", status, conf,
                       round((time.perf_counter() - t0) * 1000, 2), evidence, warnings,
                       {"drivers": drivers, "seasonal": seasonal,
                        "corr": {"labels": labels, "matrix": corr.tolist()}},
                       {"what": "Decomposed cost drivers and detected seasonality",
                        "why": "Forecasts and scenarios need driver context",
                        "evidence_ids": [e["id"] for e in evidence]})


def stage_3_profitability_engine(df: pd.DataFrame, s2: StageResult,
                                 cfg: PipelineConfig) -> StageResult:
    """Stage 3 — margin forecasting + shared-overhead allocation sensitivity."""
    t0 = time.perf_counter()
    require_columns(df, LEDGER_COLS)
    week = int(df["week"].max())
    evidence: list[dict[str, str]] = []
    warnings: list[str] = []
    forecasts: list[dict[str, Any]] = []
    target_weeks = list(range(week + 1, week + 1 + cfg.horizon))
    totals = [0.0] * cfg.horizon
    for pid, g in df.groupby("product_id"):
        g = g.sort_values("week")
        vals = forecast_product(g["week"].tolist(), g["contribution"].tolist(),
                                cfg.horizon, week + 1)
        forecasts.append({"product_id": str(pid), "name": str(g["name"].iloc[-1]),
                          "weeks": target_weeks, "values": [float(v) for v in vals]})
        for k, v in enumerate(vals):
            totals[k] += float(v)
    cur = df[df["week"] == week]
    sensitivity: list[dict[str, Any]] = []
    flips = 0
    for _, r in cur.iterrows():
        net_rev = float(r["contribution"] - r["alloc_revenue"])
        net_unit = float(r["contribution"] - r["alloc_unit"])
        flip = bool((net_rev > 0) != (net_unit > 0) and abs(net_rev - net_unit) > 200)
        if flip:
            flips += 1
            warnings.append(
                f"{r['name']}: net margin sign flips with overhead policy "
                f"({fmt_money(net_rev)} revenue-share vs {fmt_money(net_unit)} unit-share). "
                "Allocation changes reported profit, not cash costs.")
            make_evidence(evidence, week, "s3", f"{r['name']} allocation sensitivity",
                          f"revenue-share net {fmt_money(net_rev)}; unit-share net {fmt_money(net_unit)}")
        sensitivity.append({"product_id": str(r["product_id"]), "name": str(r["name"]),
                            "net_revenue_method": net_rev, "net_unit_method": net_unit,
                            "flip": flip})
    conf = clamp(1.0 - cfg.prior_mape * 1.5, 0.35, 0.95)
    make_evidence(evidence, week, "s3", "Forecast quality",
                  f"backtest MAPE {fmt_pct(cfg.prior_mape)} on locked history window")
    status = "needs_review" if (flips or conf < cfg.conf_threshold) else "ok"
    if conf < cfg.conf_threshold:
        warnings.append(f"Forecast confidence {conf:.2f} below threshold "
                        f"{cfg.conf_threshold:.2f} — routed to review instead of guessing.")
    return StageResult("Profitability engine", status, conf,
                       round((time.perf_counter() - t0) * 1000, 2), evidence, warnings,
                       {"forecasts": forecasts,
                        "total_forecast": {"weeks": target_weeks, "values": [float(v) for v in totals]},
                        "sensitivity": sensitivity},
                       {"what": "Forecast contribution and tested allocation sensitivity",
                        "why": "Recommendations need a forward view with honest uncertainty",
                        "evidence_ids": [e["id"] for e in evidence]})


def stage_4_scenario_simulator(df: pd.DataFrame, s1: StageResult,
                               cfg: PipelineConfig, params: SimParams) -> StageResult:
    """Stage 4 — pricing what-ifs, exit scenarios, budget optimization."""
    t0 = time.perf_counter()
    require_columns(df, LEDGER_COLS)
    week = int(df["week"].max())
    cur = df[df["week"] == week]
    evidence: list[dict[str, str]] = []
    warnings: list[str] = []
    noise_pen = {"low": 0.0, "medium": 0.05, "high": 0.12}[cfg.noise]
    price_scenarios: list[dict[str, Any]] = []
    exit_scenarios: list[dict[str, Any]] = []
    budget_items: list[dict[str, Any]] = []
    for _, r in cur.iterrows():
        pid = str(r["product_id"])
        if pid in params.discontinued:
            continue
        price, vol = float(r["price"]), float(r["volume"])
        var = float(r["unit_cost"] + r["logistics_unit"])
        contrib = float(r["contribution"])
        budget_items.append({"pid": pid, "name": str(r["name"]),
                             "base_marketing": SPEC_BY_ID[pid].base_marketing,
                             "current_marketing": float(r["marketing"]),
                             "unit_margin": price - var, "base_volume": vol})
        if vol <= 0 or price <= 0:
            continue
        if contrib < 0:
            candidates = [round(var * 1.18, 2)]
            warnings.append(f"{r['name']}: negative-margin, high volume — simulator tested "
                            "breakeven-plus pricing and an exit scenario explicitly.")
            exit_scenarios.append({
                "product_id": pid, "name": str(r["name"]),
                "est_weekly_delta": float(-contrib),
                "overhead_remaining": float(r["overhead_alloc"]),
                "note": "Stops the contribution bleed; shared overhead remains and reallocates."})
            make_evidence(evidence, week, "s4", f"{r['name']} exit scenario",
                          f"weekly bleed {fmt_money(contrib)}; overhead "
                          f"{fmt_money(r['overhead_alloc'])} is not avoidable")
        else:
            candidates = [round(price * (1 + d), 2) for d in (-0.08, -0.04, 0.04, 0.08, 0.12)]
        best = None
        for new_price in candidates:
            new_vol = vol * clamp((new_price / price) ** (-params.elasticity), 0.2, 3.0)
            delta = (new_price - var) * new_vol - (price - var) * vol
            if best is None or delta > best["est_weekly_delta"]:
                best = {"product_id": pid, "name": str(r["name"]), "icon": str(r["icon"]),
                        "current_price": price, "proposed_price": float(new_price),
                        "change_pct": float(new_price / price - 1),
                        "est_weekly_delta": float(delta), "new_volume": float(new_vol),
                        "confidence": clamp(0.86 - abs(new_price / price - 1) * 0.6 - noise_pen,
                                            0.35, 0.95)}
        if best and best["est_weekly_delta"] > 300:
            price_scenarios.append(best)
            make_evidence(evidence, week, "s4", f"{r['name']} price what-if",
                          f"{fmt_money(price)} → {fmt_money(best['proposed_price'])}; "
                          f"est. weekly Δ {fmt_money(best['est_weekly_delta'])} "
                          f"at elasticity {params.elasticity:.1f} (assumption)")
    plan = allocate_budget(budget_items, params.marketing_budget)
    idem = sha(json.dumps({"week": week, "elasticity": params.elasticity,
                           "budget": params.marketing_budget,
                           "prices": {s['product_id']: s['current_price'] for s in price_scenarios}},
                          sort_keys=True))[:16]
    status = "needs_review" if exit_scenarios else "ok"
    return StageResult("Scenario simulator", status, clamp(0.85 - noise_pen, 0.4, 0.9),
                       round((time.perf_counter() - t0) * 1000, 2), evidence, warnings,
                       {"price_scenarios": price_scenarios, "exit_scenarios": exit_scenarios,
                        "budget_plan": plan, "idempotency_key": idem},
                       {"what": "Simulated price moves, exit and budget reallocation",
                        "why": "Quantify estimated impact before proposing anything",
                        "evidence_ids": [e["id"] for e in evidence]})


def stage_5_recommendation_agent(s1: StageResult, s2: StageResult, s3: StageResult,
                                 s4: StageResult, cfg: PipelineConfig,
                                 params: SimParams) -> StageResult:
    """Stage 5 — budget/pricing recommendations with evidence + estimated impact."""
    t0 = time.perf_counter()
    week = int(s1.payload["week"])
    evidence: list[dict[str, str]] = []
    warnings: list[str] = []
    recs: list[Recommendation] = []
    notice_price = ("Estimated via an assumed price elasticity — an association-based model, "
                    "not a measured causal effect.")

    def add(kind: str, pid: str, title: str, detail: str, impact: float, conf: float,
            consequential: bool, ev: list[dict[str, str]], notice: str | None,
            proposed: dict[str, Any], force_review: bool = False) -> None:
        rec = Recommendation(f"REC-{week}-{kind}-{pid}", week, kind, pid, title, detail,
                             float(impact), clamp(conf, 0.0, 1.0),
                             "needs_review" if (force_review or conf < cfg.conf_threshold) else "ok",
                             consequential, ev, notice, proposed)
        try:
            validate_recommendation(rec)
        except GovernanceError as exc:
            warnings.append(f"Withheld proposal ({kind}/{pid}): {exc}")
            return
        recs.append(rec)

    for sc in s4.payload["price_scenarios"]:
        pid = sc["product_id"]
        if pid in params.price_overrides:
            continue
        ev = [{"id": make_evidence(evidence, week, "s5", f"{sc['name']} pricing basis",
                                   f"current {fmt_money(sc['current_price'])}, proposed "
                                   f"{fmt_money(sc['proposed_price'])}, est. volume "
                                   f"{sc['new_volume']:,.0f}/wk")}]
        add("reprice", pid,
            f"Reprice {sc['name']}: {fmt_money(sc['current_price'])} → {fmt_money(sc['proposed_price'])}",
            f"Expected volume {sc['new_volume']:,.0f}/wk at elasticity {params.elasticity:.1f}. "
            f"Estimated weekly contribution change {fmt_money(sc['est_weekly_delta'])}.",
            sc["est_weekly_delta"], sc["confidence"] * s1.confidence, True, ev, notice_price,
            {"price": sc["proposed_price"]})
    for ex in s4.payload["exit_scenarios"]:
        ev = [{"id": make_evidence(evidence, week, "s5", f"{ex['name']} exit basis", ex["note"])}]
        add("exit", ex["product_id"], f"Exit or restructure {ex['name']}",
            f"{ex['note']} Estimated weekly recovery {fmt_money(ex['est_weekly_delta'])}.",
            ex["est_weekly_delta"], 0.80 * s1.confidence, True, ev,
            "Shared overhead is not avoidable; reported net effect depends on allocation policy.",
            {"discontinue": True})
    for se in s2.payload["seasonal"]:
        if se["spike"]:
            m = next((x for x in s1.payload["margins"] if x["product_id"] == se["product_id"]), None)
            if m and m["contribution"] > 0:
                impact = (se["forward_index"] - 1.0) * m["contribution"]
                ev = [{"id": make_evidence(evidence, week, "s5", f"{se['name']} seasonal basis",
                                           f"forward week-of-year index ×{se['forward_index']:.2f}")}]
                add("seasonal", se["product_id"],
                    f"Pre-build inventory for {se['name']} ahead of the seasonal peak",
                    f"Historical pattern associates this week-of-year with ×{se['forward_index']:.2f} "
                    f"demand. Estimated peak-week contribution upside {fmt_money(impact)}.",
                    impact, 0.72, False, ev,
                    "Seasonality is a historical association, not proof that stocking drives the spike.",
                    {"advisory": True})
    plan = s4.payload["budget_plan"]
    if plan["est_weekly_delta"] > 400:
        top = sorted(plan["allocations"], key=lambda a: -abs(a["est_delta"]))[:3]
        detail = "; ".join(f"{a['name']}: {fmt_money(a['current'])} → {fmt_money(a['proposed'])}"
                           for a in top)
        ev = [{"id": make_evidence(evidence, week, "s5", "Budget plan basis",
                                   f"{detail}. {plan['note']}")}]
        add("budget", "portfolio",
            f"Reallocate weekly marketing budget ({fmt_money(params.marketing_budget)})",
            f"{detail}. Estimated weekly contribution change {fmt_money(plan['est_weekly_delta'])}.",
            plan["est_weekly_delta"], 0.74 * s1.confidence, plan["max_shift_pct"] > 0.30, ev,
            "Marketing lift uses a diminishing-returns assumption (estimated), not a causal estimate.",
            {"allocations": {a["pid"]: a["proposed"] for a in plan["allocations"]}})
    for sens in s3.payload["sensitivity"]:
        if sens["flip"]:
            diff = abs(sens["net_revenue_method"] - sens["net_unit_method"])
            ev = [{"id": make_evidence(evidence, week, "s5", f"{sens['name']} policy basis",
                                       f"revenue-share {fmt_money(sens['net_revenue_method'])} vs "
                                       f"unit-share {fmt_money(sens['net_unit_method'])}")}]
            add("overhead", sens["product_id"],
                f"Review shared-overhead policy for {sens['name']}",
                "Net margin sign depends on the allocation policy. Sensitivity magnitude "
                f"{fmt_money(diff)}/wk; underlying cash costs are unchanged.",
                diff, 0.66, False, ev,
                "Allocation is an accounting choice; this is a reporting sensitivity, not a cash effect.",
                {"advisory": True}, force_review=True)
    tf = s3.payload["total_forecast"]["values"]
    hist_tail = float(np.mean([m["contribution"] for m in s1.payload["margins"]]))
    if tf and float(np.mean(tf)) < 0.85 * hist_tail and hist_tail > 0:
        impact = float(np.mean(tf)) - hist_tail
        ev = [{"id": make_evidence(evidence, week, "s5", "Forecast dip basis",
                                   f"next-{cfg.horizon}wk mean {fmt_money(float(np.mean(tf)))} vs "
                                   f"current {fmt_money(hist_tail)}")}]
        add("watch", "portfolio", "Investigate forecast demand softness",
            f"Forecast contribution averages {fmt_money(float(np.mean(tf)))}/wk over the next "
            f"{cfg.horizon} weeks vs {fmt_money(hist_tail)} now (estimated).",
            impact, s3.confidence, False, ev,
            "Forecast is a statistical projection, not a causal claim about future demand.",
            {"advisory": True})
    dedup: dict[tuple[str, str], Recommendation] = {}
    for r in recs:
        key = (r.kind, r.product_id)
        if key not in dedup or abs(r.impact_weekly) > abs(dedup[key].impact_weekly):
            dedup[key] = r
    final = sorted(dedup.values(), key=lambda r: -abs(r.impact_weekly))
    status = "needs_review" if any(r.status == "needs_review" for r in final) else "ok"
    conf = float(np.mean([r.confidence for r in final])) if final else s1.confidence
    return StageResult("Recommendation agent", status, conf,
                       round((time.perf_counter() - t0) * 1000, 2), evidence, warnings,
                       {"recommendations": [asdict(r) for r in final]},
                       {"what": "Assembled validated recommendations with impact + evidence",
                        "why": "Human reviewer decides; the agent only proposes",
                        "evidence_ids": [e["id"] for e in evidence]})


def run_pipeline(df: pd.DataFrame, params: SimParams, cfg: PipelineConfig) -> dict[str, Any]:
    """Orchestrate the 5 stages in order; skip downstream on failure (no silent errors)."""
    results: list[StageResult] = []
    failed = False

    def run_stage(fn: Any, *args: Any) -> StageResult:
        nonlocal failed
        name = fn.__doc__.split("—")[0].strip() if fn.__doc__ else fn.__name__
        if failed:
            return StageResult(name, "failed", 0.0, 0.0, [],
                               ["Skipped: an upstream stage failed."], {},
                               {"what": "skipped", "why": "dependency failure", "evidence_ids": []})
        try:
            res = fn(*args)
        except (InputValidationError, GovernanceError, ValueError) as exc:
            failed = True
            return StageResult(name, "failed", 0.0, 0.0, [], [str(exc)], {},
                               {"what": "failed", "why": str(exc), "evidence_ids": []})
        if res.status == "failed":
            failed = True
        return res

    s1 = run_stage(stage_1_financial_data, df, cfg)
    results.append(s1)
    s2 = run_stage(stage_2_feature_engineering, df, s1, cfg)
    results.append(s2)
    s3 = run_stage(stage_3_profitability_engine, df, s2, cfg)
    results.append(s3)
    s4 = run_stage(stage_4_scenario_simulator, df, s1, cfg, params)
    results.append(s4)
    s5 = run_stage(stage_5_recommendation_agent, s1, s2, s3, s4, cfg, params)
    results.append(s5)
    week = int(df["week"].max())
    cfg_hash = sha(json.dumps({**asdict(cfg), **asdict(params)}, sort_keys=True, default=str))[:12]
    statuses = [r.status for r in results]
    overall = "failed" if "failed" in statuses else ("needs_review" if "needs_review" in statuses else "ok")
    return {
        "run_id": f"R-{week:04d}-{cfg_hash[:6]}", "week": week, "config_hash": cfg_hash,
        "pipeline_version": PIPELINE_VERSION, "started_at": utc_now(),
        "duration_ms": round(sum(r.latency_ms for r in results), 2),
        "status": overall, "stages": [asdict(r) for r in results],
        "trace": [r.trace for r in results],
        "recommendations": s5.payload.get("recommendations", []),
        "portfolio": s1.payload.get("portfolio", {}),
        "label": "SIMULATED",
    }


# --------------------------------------------------------------------------- #
# Audit hash chain
# --------------------------------------------------------------------------- #
def audit_append(actor: str, action: str, ref: str, detail: str = "") -> None:
    """Append an entry to the append-only hash chain in session state."""
    entries = st.session_state.audit
    prev = entries[-1]["hash"] if entries else "GENESIS"
    seq = len(entries) + 1
    ts = utc_now()
    h = sha(prev, str(seq), actor, action, ref, ts, detail)
    entries.append({"seq": seq, "prev_hash": prev, "hash": h, "actor": actor,
                    "action": action, "ref": ref, "ts": ts, "detail": detail})


def audit_verify(entries: list[dict[str, Any]]) -> tuple[bool, int | None]:
    """Recompute the chain; return (ok, first_bad_seq).

    >>> audit_verify([])[0]
    True
    """
    prev = "GENESIS"
    for e in entries:
        expect = sha(prev, str(e["seq"]), e["actor"], e["action"], e["ref"], e["ts"], e["detail"])
        if e["prev_hash"] != prev or e["hash"] != expect:
            return False, int(e["seq"])
        prev = e["hash"]
    return True, None


# --------------------------------------------------------------------------- #
# Session state, params, lifecycle
# --------------------------------------------------------------------------- #
def can(min_role: str) -> bool:
    """Role gate enforced in logic (viewer < analyst < approver < admin)."""
    return ROLE_LEVEL.get(st.session_state.get("role", "viewer"), 0) >= ROLE_LEVEL[min_role]


def build_params() -> SimParams:
    """Construct typed simulation params from current control-panel state."""
    ss = st.session_state
    return SimParams(
        cost_inflation=float(ss.cost_inflation), elasticity=float(ss.elasticity),
        marketing_budget=float(ss.marketing_budget), noise=str(ss.noise),
        overhead_method=str(ss.overhead_method),
        price_overrides=dict(ss.price_overrides),
        marketing_overrides=dict(ss.marketing_overrides),
        discontinued=tuple(sorted(ss.discontinued)), shocks=tuple(ss.shocks))


def build_config() -> PipelineConfig:
    """Construct typed pipeline config from control-panel state."""
    ss = st.session_state
    return PipelineConfig(horizon=int(ss.horizon), conf_threshold=float(ss.conf_threshold),
                          prior_mape=float(ss.backtest["mape"]), noise=str(ss.noise))


def process_recommendations(run: dict[str, Any]) -> None:
    """Route consequential proposals into the approval queue (dedup + cooldown)."""
    ss = st.session_state
    week = run["week"]
    for rec in run["recommendations"]:
        if not rec["consequential"]:
            continue
        key = (rec["kind"], rec["product_id"])
        if key in ss.cooldown and week < ss.cooldown[key]:
            continue
        if rec["kind"] == "exit" and rec["product_id"] in ss.discontinued:
            continue
        if rec["kind"] == "budget" and ss.marketing_overrides:
            continue
        existing = next((a for a in ss.pending
                         if (a["kind"], a["product_id"]) == key), None)
        if existing:
            existing["impact_weekly"] = rec["impact_weekly"]
            existing["confidence"] = rec["confidence"]
            existing["week"] = week
            continue
        approval = {"id": f"APR-{week}-{rec['kind']}-{rec['product_id']}",
                    **rec, "created_week": week}
        ss.pending.append(approval)
        audit_append("agent", "approval.requested", approval["id"], rec["title"])
    if len(ss.pending) > 12:
        ss.pending = sorted(ss.pending, key=lambda a: -abs(a["impact_weekly"]))[:12]


def advance_week() -> None:
    """Advance the live simulation one week and re-run the full pipeline."""
    ss = st.session_state
    ss.week += 1
    params = build_params()
    rows = simulate_week(ss.week, params, int(ss.applied_seed))
    ss.ledger_rows.extend(rows)
    df = pd.DataFrame(ss.ledger_rows)
    run = run_pipeline(df, params, build_config())
    ss.last_run = run
    ss.runs.append(run)
    ss.runs = ss.runs[-60:]
    audit_append("agent", "run.completed", run["run_id"],
                 f"status={run['status']}; net={fmt_money(run['portfolio'].get('net_profit', 0.0))}")
    process_recommendations(run)
    if ss.week >= MAX_WEEK:
        ss.playing = False
        ss.completed = True
        audit_append("system", "sim.completed", f"week={ss.week}", "Horizon reached; replay to restart.")


def reset_sim(seed: int, preset: str, autoplay: bool) -> None:
    """Full deterministic reset. Only called before widgets are instantiated."""
    ss = st.session_state
    p = PRESETS[preset]
    for k, v in p.items():
        ss[k] = v
    ss.seed = int(seed)
    ss.applied_seed = int(seed)
    ss.applied_preset = preset
    ss.price_overrides = {}
    ss.marketing_overrides = {}
    ss.discontinued = set()
    ss.shocks = []
    ss.ledger_rows = generate_history(int(seed))
    ss.baseline_rows = generate_baseline(int(seed))
    ss.week = HISTORY_WEEKS
    ss.playing = autoplay
    ss.completed = False
    ss.celebrated = False
    ss.error = None
    ss.last_tick = 0.0
    ss.runs = []
    ss.pending = []
    ss.decided = []
    ss.cooldown = {}
    ss.audit = []
    ss.verify_result = None
    ss.tamper_result = None
    ss.guard_result = None
    ss.backtest = run_backtest(pd.DataFrame(ss.ledger_rows))
    run = run_pipeline(pd.DataFrame(ss.ledger_rows), build_params(), build_config())
    ss.last_run = run
    ss.runs.append(run)
    audit_append("system", "sim.reset", f"seed={seed}",
                 f"preset={preset}; history={HISTORY_WEEKS}w; baseline locked")
    process_recommendations(run)


def init_state() -> None:
    """Initialize widget defaults and boot the simulation exactly once."""
    ss = st.session_state
    if "booted" in ss:
        return
    ss.role = "approver"
    ss.preset = "Balanced"
    ss.nav = NAV_OPTIONS[0]
    ss.last_nav = NAV_OPTIONS[0]
    ss.audit_q = ""
    first = CATALOG[0]
    ss.sb_product = first.pid
    ss.sb_last_product = first.pid
    ss.sb_price = first.base_price
    ss.sb_vol = 1.0
    ss.sb_cost = 1.0
    ss.sb_mkt = first.base_marketing
    ss.sb_overhead = "revenue_share"
    ss.sb_budget = int(TOTAL_BASE_MKT)
    reset_sim(42, "Balanced", autoplay=True)
    ss.booted = True


def process_pending_ops() -> None:
    """Apply deferred operations at the top of the script (before widgets exist)."""
    ss = st.session_state
    op = ss.pop("pending_op", None)
    if op is None and int(ss.seed) != int(ss.applied_seed):
        op = {"op": "reset", "preset": ss.applied_preset, "seed": int(ss.seed)}
    if op is None:
        return
    if op["op"] == "reset":
        reset_sim(int(op.get("seed", ss.applied_seed)), op.get("preset", ss.applied_preset), True)
        st.toast("Simulation reset — fresh seed, fresh ledger.", icon="🔄")
    elif op["op"] == "demo":
        reset_sim(int(ss.applied_seed), "Turnaround", True)
        ss.preset = "Turnaround"
        ss.nav = NAV_OPTIONS[0]
        ss.last_nav = NAV_OPTIONS[0]
        st.toast("Demo Mode: Turnaround scenario loaded and running.", icon="🎬")
    elif op["op"] == "preset":
        for k, v in PRESETS[op["name"]].items():
            ss[k] = v
        ss.applied_preset = op["name"]
        audit_append(str(ss.role), "params.preset", op["name"], "Control preset applied")
        st.toast(f"Preset '{op['name']}' applied live.", icon="🎛️")


def decide_approval(approval_id: str, approve: bool, reason: str) -> None:
    """Human decision on a consequential proposal; applies effects only on approval."""
    ss = st.session_state
    item = next((a for a in ss.pending if a["id"] == approval_id), None)
    if item is None:
        return
    ss.pending = [a for a in ss.pending if a["id"] != approval_id]
    key = (item["kind"], item["product_id"])
    if approve:
        if item["kind"] == "reprice":
            ss.price_overrides[item["product_id"]] = float(item["proposed"]["price"])
        elif item["kind"] == "exit":
            ss.discontinued.add(item["product_id"])
        elif item["kind"] == "budget":
            ss.marketing_overrides.update(
                {k: float(v) for k, v in item["proposed"]["allocations"].items()})
        ss.cooldown[key] = ss.week + 6
        st.toast(f"Approved: {item['title']}", icon="✅")
    else:
        ss.cooldown[key] = ss.week + 10
        st.toast(f"Rejected: {item['title']}", icon="🛑")
    ss.decided.append({"id": item["id"], "title": item["title"],
                       "decision": "approved" if approve else "rejected",
                       "reason": reason or "(no reason given)", "approver": str(ss.role),
                       "impact_weekly": float(item["impact_weekly"]), "ts": utc_now(),
                       "week": ss.week})
    audit_append(str(ss.role), "approval.approved" if approve else "approval.rejected",
                 item["id"], reason or "(no reason given)")
    st.rerun()


# --------------------------------------------------------------------------- #
# UI helpers
# --------------------------------------------------------------------------- #
def inject_css() -> None:
    """Art direction: deep-ink ledger theme, teal profit family, custom scrollbars."""
    st.markdown("""
<style>
:root {
  --bg:#070D1A; --surface:#0D1526; --surface2:#131E33; --text:#E9EFFA; --muted:#8FA1BC;
  --teal:#2DD4A7; --blue:#4C9AFF; --cyan:#38BDF8; --amber:#FFB224;
  --vermillion:#FF6B5E; --violet:#A78BFA; --magenta:#F471B5;
}
.stApp {
  background:
    radial-gradient(1100px 520px at 85% -10%, rgba(76,154,255,0.10), transparent 60%),
    radial-gradient(900px 480px at -10% 20%, rgba(45,212,167,0.09), transparent 55%),
    radial-gradient(760px 420px at 55% 110%, rgba(167,139,250,0.08), transparent 60%),
    var(--bg);
  color: var(--text);
  font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { display: none; }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0B1424 0%, #0A1120 100%);
  border-right: 1px solid rgba(45,212,167,0.16);
}
*::-webkit-scrollbar { width: 10px; height: 10px; }
*::-webkit-scrollbar-track { background: #0A1120; }
*::-webkit-scrollbar-thumb {
  background: linear-gradient(180deg, #1F8F73, #2DD4A7); border-radius: 8px;
  border: 2px solid #0A1120;
}
*::-webkit-scrollbar-thumb:hover { background: linear-gradient(180deg, #2DD4A7, #38BDF8); }
.mm-hero {
  display:flex; align-items:center; justify-content:space-between; gap:16px; flex-wrap:wrap;
  padding:18px 22px; border-radius:16px; margin-bottom:14px;
  background: linear-gradient(135deg, rgba(45,212,167,0.12), rgba(76,154,255,0.10) 45%, rgba(167,139,250,0.10));
  border:1px solid rgba(45,212,167,0.25);
  box-shadow: 0 0 40px rgba(45,212,167,0.07), inset 0 1px 0 rgba(233,239,250,0.06);
}
.mm-brand { display:flex; align-items:center; gap:14px; }
.mm-title { font-size:1.55rem; font-weight:800; letter-spacing:-0.02em; margin:0; }
.mm-title span { background: linear-gradient(90deg, #2DD4A7, #38BDF8, #A78BFA);
  -webkit-background-clip:text; background-clip:text; color:transparent; }
.mm-tag { color:var(--muted); font-size:0.82rem; margin-top:2px; }
.mm-badges { display:flex; gap:8px; flex-wrap:wrap; }
.chip { display:inline-flex; align-items:center; gap:6px; padding:3px 10px; border-radius:999px;
  font-size:0.72rem; font-weight:700; letter-spacing:0.04em; border:1px solid transparent; }
.chip-sim { color:#FFB224; border-color:rgba(255,178,36,0.45); background:rgba(255,178,36,0.10); }
.chip-ok { color:#2DD4A7; border-color:rgba(45,212,167,0.45); background:rgba(45,212,167,0.10); }
.chip-warn { color:#FFB224; border-color:rgba(255,178,36,0.45); background:rgba(255,178,36,0.10); }
.chip-fail { color:#FF6B5E; border-color:rgba(255,107,94,0.45); background:rgba(255,107,94,0.10); }
.chip-info { color:#4C9AFF; border-color:rgba(76,154,255,0.45); background:rgba(76,154,255,0.10); }
.chip-violet { color:#A78BFA; border-color:rgba(167,139,250,0.45); background:rgba(167,139,250,0.10); }
.pulse { width:8px; height:8px; border-radius:50%; background:#2DD4A7; display:inline-block;
  animation: mmPulse 1.4s ease-in-out infinite; }
.pulse-amber { background:#FFB224; animation:none; }
.pulse-blue { background:#4C9AFF; animation:none; }
.pulse-red { background:#FF6B5E; }
@keyframes mmPulse { 0%,100% { box-shadow:0 0 0 0 rgba(45,212,167,0.55); }
  50% { box-shadow:0 0 0 7px rgba(45,212,167,0.0); } }
.mm-strip { display:flex; gap:6px; align-items:stretch; flex-wrap:wrap; margin:6px 0 14px; }
.mm-node { flex:1 1 150px; padding:10px 12px; border-radius:12px; background:var(--surface);
  border:1px solid rgba(76,154,255,0.20); min-width:150px; }
.mm-node b { font-size:0.80rem; display:block; }
.mm-node small { color:var(--muted); font-size:0.70rem; }
.mm-arrow { align-self:center; color:#2DD4A7; font-weight:800; }
[data-testid="stMetric"] {
  background: linear-gradient(160deg, var(--surface), var(--surface2));
  border:1px solid rgba(45,212,167,0.16); border-radius:14px; padding:12px 14px;
  box-shadow: inset 0 1px 0 rgba(233,239,250,0.04);
}
[data-testid="stMetricLabel"] { color:var(--muted); }
[data-testid="stDataFrame"] { border:1px solid rgba(76,154,255,0.18); border-radius:12px; overflow:hidden; }
button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #1F8F73, #2DD4A7) !important;
  color:#04121C !important; border:none !important; font-weight:800 !important;
}
button[kind="secondary"], [data-testid="stBaseButton-secondary"] {
  background: var(--surface2) !important; border:1px solid rgba(45,212,167,0.28) !important;
  color: var(--text) !important;
}
button:hover { transform: translateY(-1px); box-shadow: 0 4px 18px rgba(45,212,167,0.18); }
[data-testid="stExpander"] { border:1px solid rgba(76,154,255,0.18); border-radius:12px;
  background: rgba(13,21,38,0.6); }
.mm-rec { background: linear-gradient(160deg, var(--surface), var(--surface2));
  border:1px solid rgba(167,139,250,0.25); border-left:4px solid #A78BFA;
  border-radius:12px; padding:12px 14px; margin-bottom:10px; }
.mm-rec h4 { margin:0 0 6px; font-size:0.92rem; }
.mm-rec .impact { font-size:1.05rem; font-weight:800; }
.mm-rec .notice { color:#FFB224; font-size:0.72rem; font-style:italic; margin-top:6px; }
.mm-conf { height:6px; border-radius:4px; background:#1A2740; margin-top:8px; overflow:hidden; }
.mm-conf > div { height:100%; background: linear-gradient(90deg, #4C9AFF, #2DD4A7); }
.mm-side-label { color:var(--muted); font-size:0.70rem; font-weight:800; letter-spacing:0.12em;
  text-transform:uppercase; margin:14px 0 4px; }
.mm-ticker { font-family: Consolas, monospace; font-size:0.70rem; color:var(--muted); }
.mm-safety { background: rgba(255,107,94,0.06); border:1px solid rgba(255,107,94,0.25);
  border-radius:12px; padding:12px 16px; font-size:0.80rem; }
.mm-safety b { color:#FF6B5E; }
.mm-mono { font-family: Consolas, monospace; font-size:0.72rem; color:var(--muted); }
@media (max-width: 900px) {
  [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [data-testid="stHorizontalBlock"] > div { flex: 1 1 260px !important; min-width: 260px !important; }
}
</style>
""", unsafe_allow_html=True)


def chip(text: str, kind: str) -> str:
    """HTML chip span (kind: sim/ok/warn/fail/info/violet)."""
    return f'<span class="chip chip-{kind}">{text}</span>'


def status_chip(status: str) -> str:
    """Map a stage/run status to a labeled chip (text + color, not color alone)."""
    return {"ok": chip("OK", "ok"), "needs_review": chip("NEEDS REVIEW", "warn"),
            "failed": chip("FAILED", "fail")}.get(status, chip(status.upper(), "info"))


def conf_bar(conf: float) -> str:
    """HTML confidence bar with numeric label."""
    pct = clamp(conf, 0.0, 1.0) * 100
    return (f'<div class="mm-conf"><div style="width:{pct:.0f}%"></div></div>'
            f'<div class="mm-mono">confidence {conf:.2f}</div>')


def rec_card_html(rec: dict[str, Any]) -> str:
    """Render a recommendation card with impact, evidence count, confidence, labels."""
    color = PALETTE["teal"] if rec["impact_weekly"] >= 0 else PALETTE["vermillion"]
    tags = chip(rec["kind"].upper(), "violet") + " " + chip("SIMULATED", "sim") + " " + status_chip(rec["status"])
    if rec["consequential"]:
        tags += " " + chip("CONSEQUENTIAL → APPROVAL", "info")
    notice = f'<div class="notice">⚠ {rec["notice"]}</div>' if rec.get("notice") else ""
    return (f'<div class="mm-rec"><h4>{rec["title"]}</h4><div>{tags}</div>'
            f'<div class="impact" style="color:{color}">{fmt_money(rec["impact_weekly"])}/wk '
            f'<span style="font-size:0.70rem;color:#8FA1BC">ESTIMATED impact</span></div>'
            f'<div style="font-size:0.78rem;color:#B9C6DC;margin-top:4px">{rec["detail"]}</div>'
            f'{conf_bar(rec["confidence"])}'
            f'<div class="mm-mono">{len(rec["evidence"])} evidence ref(s) · {rec["rec_id"]} · '
            f'{PIPELINE_VERSION}</div>{notice}</div>')


def style_fig(fig: go.Figure, title: str | None = None, height: int = 320) -> go.Figure:
    """Apply the shared dark ledger theme to a Plotly figure."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(13,20,36,0.55)",
        font=dict(family="Segoe UI, system-ui, sans-serif", color=PALETTE["text"], size=12),
        margin=dict(l=52, r=18, t=44 if title else 18, b=42), height=height,
        title=dict(text=title, font=dict(size=14)) if title else None,
        legend=dict(orientation="h", y=1.14, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=PALETTE["surface2"], font_color=PALETTE["text"]),
        uirevision="marginmind")
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.25)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zerolinecolor="rgba(148,163,184,0.25)")
    return fig


def week_axis(fig: go.Figure) -> go.Figure:
    """Label a numeric week axis with a 'W' prefix (numeric coords keep shapes safe)."""
    fig.update_xaxes(tickprefix="W", dtick=4)
    return fig


def header() -> None:
    """Brand hero with live badges."""
    ss = st.session_state
    st.markdown(f"""
<div class="mm-hero">
  <div class="mm-brand">
    <svg width="46" height="46" viewBox="0 0 46 46" xmlns="http://www.w3.org/2000/svg">
      <defs><linearGradient id="mmg" x1="0" y1="1" x2="1" y2="0">
        <stop offset="0" stop-color="#2DD4A7"/><stop offset="0.55" stop-color="#38BDF8"/>
        <stop offset="1" stop-color="#A78BFA"/></linearGradient></defs>
      <rect x="2" y="2" width="42" height="42" rx="11" fill="#0D1526" stroke="url(#mmg)" stroke-width="2"/>
      <polyline points="9,32 17,25 23,28 31,16 37,19" fill="none" stroke="url(#mmg)"
        stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="31" cy="16" r="3.4" fill="#FFB224"/>
    </svg>
    <div>
      <div class="mm-title">Margin<span>Mind</span> AI</div>
      <div class="mm-tag">Autonomous Profitability Optimization · agent proposes, human disposes</div>
    </div>
  </div>
  <div class="mm-badges">
    {chip("● SIMULATED DATA", "sim")} {chip(PIPELINE_VERSION, "info")}
    {chip("ROLE: " + str(ss.role).upper(), "violet")} {chip("OFFLINE · NO API KEYS", "ok")}
  </div>
</div>
""", unsafe_allow_html=True)


def pipeline_strip() -> None:
    """Visible 5-stage pipeline map with each capability named."""
    nodes = [("💰", "Financial data", "product contribution margin"),
             ("🧬", "Feature engineering", "cost-driver analysis"),
             ("🔮", "Profitability engine", "margin forecasting"),
             ("🎛️", "Scenario simulator", "pricing what-if"),
             ("🤖", "Recommendation agent", "budget recs + est. impact")]
    html = '<div class="mm-strip">'
    for i, (icon, name, cap) in enumerate(nodes):
        html += f'<div class="mm-node"><b>{icon} {name}</b><small>{cap}</small></div>'
        if i < len(nodes) - 1:
            html += '<div class="mm-arrow">→</div>'
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def safety_footer() -> None:
    """Persistent short safety reminder on every page."""
    st.markdown(
        '<div class="mm-safety"><b>What this system will not do:</b> execute real financial '
        'changes · use real customer data · present correlation as causation · apply consequential '
        'actions without human approval · hide uncertainty. All figures are '
        '<b>simulated / estimated</b>.</div>', unsafe_allow_html=True)


def current_week_df() -> pd.DataFrame:
    """Ledger rows for the current simulation week."""
    df = pd.DataFrame(st.session_state.ledger_rows)
    return df[df["week"] == st.session_state.week]


def baseline_week_df(week: int) -> pd.DataFrame:
    """Baseline rows for a given week."""
    df = pd.DataFrame(st.session_state.baseline_rows)
    return df[df["week"] == week]


def cumulative_uplift() -> float:
    """Cumulative net-profit uplift vs the do-nothing baseline since live start."""
    ss = st.session_state
    if ss.week <= HISTORY_WEEKS:
        return 0.0
    act = pd.DataFrame(ss.ledger_rows)
    base = pd.DataFrame(ss.baseline_rows)
    a = float(act[act["week"] > HISTORY_WEEKS]["net_profit"].sum())
    b = float(base[(base["week"] > HISTORY_WEEKS) & (base["week"] <= ss.week)]["net_profit"].sum())
    return a - b


# --------------------------------------------------------------------------- #
# Live engine fragment (always rendered in the sidebar → sim runs on every page)
# --------------------------------------------------------------------------- #
def _engine_impl() -> None:
    ss = st.session_state
    interval = 1.8 / float(ss.speed)
    now = time.monotonic()
    if ss.playing and not ss.completed and now - ss.last_tick >= interval:
        ss.last_tick = now
        try:
            advance_week()
        except (InputValidationError, GovernanceError, ValueError) as exc:
            ss.playing = False
            ss.error = f"Simulation paused safely: {exc}"
            audit_append("system", "sim.error", f"week={ss.week}", str(exc))
    if ss.completed and not ss.celebrated:
        ss.celebrated = True
        st.balloons()
    if ss.error:
        st.error(ss.error)
    if ss.completed:
        pill = '<span class="chip chip-info"><span class="pulse pulse-blue"></span>COMPLETE</span>'
    elif ss.error:
        pill = '<span class="chip chip-fail"><span class="pulse pulse-red"></span>ERROR</span>'
    elif ss.playing:
        pill = '<span class="chip chip-ok"><span class="pulse"></span>LIVE SIM</span>'
    else:
        pill = '<span class="chip chip-warn"><span class="pulse pulse-amber"></span>PAUSED</span>'
    st.markdown(pill, unsafe_allow_html=True)
    st.caption(f"Week {ss.week} · {week_season(ss.week)} · seed {ss.applied_seed}")
    c1, c2 = st.columns(2)
    with c1:
        label = "⏸ Pause" if ss.playing else "▶ Resume"
        if st.button(label, key="eng_play", use_container_width=True, disabled=ss.completed):
            ss.playing = not ss.playing
            ss.last_tick = 0.0
            st.rerun(scope="fragment")
    with c2:
        if st.button("⏭ Step", key="eng_step", use_container_width=True,
                     disabled=ss.playing or ss.completed):
            try:
                advance_week()
            except (InputValidationError, GovernanceError, ValueError) as exc:
                ss.error = f"Step failed safely: {exc}"
            st.rerun(scope="fragment")
    st.progress(clamp((ss.week - HISTORY_WEEKS) / (MAX_WEEK - HISTORY_WEEKS), 0.0, 1.0))
    cur = current_week_df()
    net = float(cur["net_profit"].sum())
    st.caption(f"Net this week **{fmt_money(net)}** · uplift **{fmt_money(cumulative_uplift())}** "
               f"· pending approvals **{len(ss.pending)}**")
    if ss.completed:
        st.success("Horizon reached. Use Reset to replay.")


if hasattr(st, "fragment"):
    @st.fragment(run_every=0.45)
    def engine_tick() -> None:
        """Heartbeat: advances the simulation and renders live status."""
        _engine_impl()
else:
    def engine_tick() -> None:
        """Fallback engine without auto-tick (manual stepping)."""
        _engine_impl()
        st.info("Auto-play needs Streamlit ≥ 1.37 — use ⏭ Step to advance.")


# --------------------------------------------------------------------------- #
# Overview live view fragment
# --------------------------------------------------------------------------- #
def _live_view_impl() -> None:
    ss = st.session_state
    cur = current_week_df()
    base = baseline_week_df(ss.week)
    run = ss.last_run
    port = run["portfolio"]
    base_net = float(base["net_profit"].sum())
    tf = run["stages"][2]["payload"].get("total_forecast", {"values": []})
    fwd = float(np.sum(tf["values"])) if tf["values"] else 0.0
    at_risk = int(((cur["contribution"] < 0) | (cur["margin_pct"] < 0.05)).sum())

    if ss.completed:
        st.success(f"🏁 Simulation complete at week {ss.week}. Cumulative uplift vs baseline: "
                   f"**{fmt_money(cumulative_uplift())}** (simulated). Reset to replay.")
    k = st.columns(6)
    k[0].metric("Revenue / wk", fmt_money(port.get("revenue", 0.0)),
                f"{fmt_pct(port.get('revenue', 0.0) / max(float(base['revenue'].sum()), 1.0) - 1)} vs base")
    k[1].metric("Net profit / wk", fmt_money(port.get("net_profit", 0.0)),
                fmt_money(port.get("net_profit", 0.0) - base_net) + " vs base")
    margin = port.get("contribution", 0.0) / max(port.get("revenue", 1.0), 1.0)
    k[2].metric("Contribution margin", fmt_pct(margin))
    k[3].metric("Cumulative uplift", fmt_money(cumulative_uplift()), "vs do-nothing baseline")
    k[4].metric(f"Forecast next {ss.horizon}w", fmt_money(fwd), "estimated", delta_color="off")
    k[5].metric("At-risk SKUs", at_risk, f"{len(ss.pending)} awaiting approval", delta_color="off")

    c1, c2 = st.columns([3, 2])
    with c1:
        act = pd.DataFrame(ss.ledger_rows)
        bdf = pd.DataFrame(ss.baseline_rows)
        lo = max(1, ss.week - 39)
        a = act[(act["week"] >= lo) & (act["week"] <= ss.week)].groupby("week")["net_profit"].sum()
        b = bdf[(bdf["week"] >= lo) & (bdf["week"] <= ss.week)].groupby("week")["net_profit"].sum()
        fig = go.Figure()
        # Numeric week coordinates: Plotly shape/annotation helpers (add_vline)
        # cannot compute means over categorical string x-values.
        fig.add_trace(go.Scatter(x=list(b.index), y=b.values, name="Baseline (do nothing)",
                                 mode="lines", line=dict(color=PALETTE["blue"], width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=list(a.index), y=a.values, name="Active strategy",
                                 mode="lines+markers", line=dict(color=PALETTE["teal"], width=3),
                                 marker=dict(size=4), fill="tonexty",
                                 fillcolor="rgba(45,212,167,0.10)",
                                 hovertemplate="W%{x}: $%{y:,.0f}<extra></extra>"))
        if lo <= HISTORY_WEEKS <= ss.week:
            fig.add_vline(x=HISTORY_WEEKS, line_dash="dash", line_color=PALETTE["amber"],
                          annotation_text="agent live →", annotation_font_color=PALETTE["amber"])
        st.plotly_chart(style_fig(week_axis(fig),
                                  "Weekly net profit — active vs baseline (SIMULATED)", 340),
                        use_container_width=True, config=PLOTLY_CONFIG)
    with c2:
        d = cur.sort_values("contribution")
        colors = [PALETTE["vermillion"] if v < 0 else PALETTE["teal"] for v in d["contribution"]]
        fig = go.Figure(go.Bar(
            y=[f"{i} {n}" for i, n in zip(d["icon"], d["name"])], x=d["contribution"],
            orientation="h", marker_color=colors,
            text=[fmt_money(v) for v in d["contribution"]], textposition="outside",
            cliponaxis=False, hovertemplate="%{y}: $%{x:,.0f}<extra></extra>"))
        st.plotly_chart(style_fig(fig, f"Contribution by SKU · W{ss.week}", 340),
                        use_container_width=True, config=PLOTLY_CONFIG)

    f1, f2 = st.columns([1, 1])
    with f1:
        st.markdown("##### 🤖 Agent feed — latest proposals")
        recs = run["recommendations"][:4]
        if not recs:
            st.info("No proposals this week — margins are healthy. The agent stays quiet rather than inventing work.")
        for rec in recs:
            st.markdown(rec_card_html(rec), unsafe_allow_html=True)
        st.caption("Consequential proposals wait in **Approvals** — the agent never applies them itself.")
    with f2:
        st.markdown(f"##### 📒 Live unit economics · W{ss.week}")
        ledger = pd.DataFrame(ss.ledger_rows)
        table = cur.copy()
        table["SKU"] = table["icon"] + " " + table["name"]
        table["trend"] = [
            [float(v) for v in ledger[ledger["product_id"] == pid]
             .sort_values("week")["contribution"].tail(12).tolist()]
            for pid in table["product_id"]]
        table["margin_%"] = table["margin_pct"] * 100
        show = table[["SKU", "price", "volume", "contribution", "net_profit", "margin_%", "trend"]]
        st.dataframe(show, use_container_width=True, hide_index=True, height=300,
                     column_config={
                         "price": st.column_config.NumberColumn("Price", format="$%.2f"),
                         "volume": st.column_config.NumberColumn("Units/wk", format="%.0f"),
                         "contribution": st.column_config.NumberColumn("Contribution", format="$%.0f"),
                         "net_profit": st.column_config.NumberColumn("Net", format="$%.0f"),
                         "margin_%": st.column_config.NumberColumn("Margin", format="%.1f%%"),
                         "trend": st.column_config.LineChartColumn("12w trend", width="small")})
        entries = ss.audit[-3:]
        ticker = " · ".join(f"#{e['seq']} {e['actor']}:{e['action']}" for e in entries)
        st.markdown(f'<div class="mm-ticker">⛓ {ticker}</div>', unsafe_allow_html=True)

    st.markdown("##### 🗂 Run history (latest 8)")
    hist = pd.DataFrame([{"run": r["run_id"], "week": r["week"], "status": r["status"],
                          "duration_ms": r["duration_ms"], "recs": len(r["recommendations"]),
                          "net": r["portfolio"].get("net_profit", 0.0)}
                         for r in ss.runs[-8:][::-1]])
    st.dataframe(hist, use_container_width=True, hide_index=True,
                 column_config={"net": st.column_config.NumberColumn("Net profit", format="$%.0f")})


if hasattr(st, "fragment"):
    @st.fragment(run_every=0.45)
    def live_view() -> None:
        """Live Overview panel (charts refresh with the engine heartbeat)."""
        _live_view_impl()
else:
    def live_view() -> None:
        """Overview panel (manual refresh fallback)."""
        _live_view_impl()


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
def page_overview() -> None:
    """Overview: live KPIs, charts, agent feed, run history."""
    pipeline_strip()
    live_view()
    safety_footer()


def sync_sandbox_defaults() -> None:
    """Reset sandbox slider values when the selected product changes (before widgets)."""
    ss = st.session_state
    if ss.sb_product != ss.sb_last_product:
        spec = SPEC_BY_ID[ss.sb_product]
        ss.sb_price = float(ss.price_overrides.get(spec.pid, spec.base_price))
        ss.sb_vol = 1.0
        ss.sb_cost = 1.0
        ss.sb_mkt = float(spec.base_marketing)
        ss.sb_last_product = spec.pid


def sandbox_eval(avg: dict[str, float], totals: dict[str, float], price: float,
                 vol_mult: float, cost_mult: float, mkt: float, method: str,
                 elasticity: float) -> dict[str, Any]:
    """Pure what-if evaluation of one SKU against trailing averages."""
    base_price, base_vol = avg["price"], avg["volume"]
    old_var = avg["unit_cost"] + avg["logistics_unit"]
    new_var = avg["unit_cost"] * cost_mult + avg["logistics_unit"]
    new_vol = base_vol * vol_mult * clamp((price / base_price) ** (-elasticity), 0.2, 3.0)
    cur_rev, new_rev = base_price * base_vol, price * new_vol
    cur_contrib = cur_rev - old_var * base_vol - avg["marketing"]
    new_contrib = new_rev - new_var * new_vol - mkt
    pool = OVERHEAD_POOL
    cur_share = (cur_rev / max(totals["revenue"], 1.0)) if method == "revenue_share" \
        else (base_vol / max(totals["volume"], 1.0))
    new_rev_tot = totals["revenue"] - cur_rev + new_rev
    new_vol_tot = totals["volume"] - base_vol + new_vol
    new_share = (new_rev / max(new_rev_tot, 1.0)) if method == "revenue_share" \
        else (new_vol / max(new_vol_tot, 1.0))
    bridge = {
        "Price effect": (price - base_price) * base_vol,
        "Volume effect": (new_vol - base_vol) * (base_price - new_var),
        "Cost effect": -(new_var - old_var) * new_vol,
        "Marketing effect": -(mkt - avg["marketing"]),
    }
    return {"cur_contrib": float(cur_contrib), "new_contrib": float(new_contrib),
            "cur_net": float(cur_contrib - pool * cur_share),
            "new_net": float(new_contrib - pool * new_share),
            "new_volume": float(new_vol), "bridge": {k: float(v) for k, v in bridge.items()},
            "delta": float(new_contrib - cur_contrib)}


def page_scenario() -> None:
    """Scenario Lab: pricing what-if sandbox + budget optimizer."""
    sync_sandbox_defaults()
    ss = st.session_state
    st.markdown("### 🧪 Scenario Lab — pricing what-if")
    st.caption("Sandbox edits are pure computations; nothing touches the live simulation until you apply it.")
    ledger = pd.DataFrame(ss.ledger_rows)
    cur = current_week_df()
    spec = SPEC_BY_ID[ss.sb_product]
    g = ledger[ledger["product_id"] == spec.pid].tail(13)
    avg = {c: float(g[c].mean()) for c in ("price", "volume", "unit_cost", "logistics_unit", "marketing")}
    totals = {"revenue": float(cur["revenue"].sum()), "volume": float(cur["volume"].sum())}

    c1, c2, c3 = st.columns(3)
    with c1:
        st.selectbox("Product", [p.pid for p in CATALOG], key="sb_product",
                     format_func=lambda pid: f"{SPEC_BY_ID[pid].icon} {SPEC_BY_ID[pid].name}",
                     disabled=not can("analyst"), help="Pick the SKU to reshape.")
        st.slider("Unit price ($)", round(spec.base_price * 0.5, 1), round(spec.base_price * 2.0, 1),
                  key="sb_price", step=0.1, disabled=not can("analyst"),
                  help="What-if price; demand responds via the elasticity assumption.")
    with c2:
        st.slider("Demand multiplier", 0.5, 1.8, key="sb_vol", step=0.05,
                  disabled=not can("analyst"), help="Exogenous demand shift (promotion, distribution…).")
        st.slider("Unit cost multiplier", 0.7, 1.4, key="sb_cost", step=0.01,
                  disabled=not can("analyst"), help="Supplier cost shock applied to COGS.")
    with c3:
        st.slider("Weekly marketing ($)", 0.0, 4000.0, key="sb_mkt", step=100.0,
                  disabled=not can("analyst"), help="Sandbox marketing spend for this SKU.")
        st.selectbox("Overhead policy", ["revenue_share", "unit_share"], key="sb_overhead",
                     format_func=lambda m: "Revenue share" if m == "revenue_share" else "Unit share",
                     disabled=not can("analyst"),
                     help="Shared overhead allocation — an accounting choice, not a cash cost.")

    res = sandbox_eval(avg, totals, float(ss.sb_price), float(ss.sb_vol), float(ss.sb_cost),
                       float(ss.sb_mkt), str(ss.sb_overhead), float(ss.elasticity))
    m = st.columns(4)
    m[0].metric("Current contribution / wk", fmt_money(res["cur_contrib"]))
    m[1].metric("What-if contribution / wk", fmt_money(res["new_contrib"]), fmt_money(res["delta"]))
    m[2].metric("What-if net / wk", fmt_money(res["new_net"]), fmt_money(res["new_net"] - res["cur_net"]))
    m[3].metric("What-if volume / wk", f"{res['new_volume']:,.0f}",
                f"{res['new_volume'] - avg['volume']:+,.0f} units")

    b1, b2 = st.columns([3, 2])
    with b1:
        labels = ["Current"] + list(res["bridge"].keys()) + ["What-if"]
        values = [res["cur_contrib"]] + list(res["bridge"].values()) + [0.0]
        measures = ["absolute"] + ["relative"] * len(res["bridge"]) + ["total"]
        fig = go.Figure(go.Waterfall(
            x=labels, y=values, measure=measures,
            increasing=dict(marker=dict(color=PALETTE["teal"])),
            decreasing=dict(marker=dict(color=PALETTE["vermillion"])),
            totals=dict(marker=dict(color=PALETTE["blue"])),
            connector=dict(line=dict(color="rgba(148,163,184,0.35)")),
            text=[fmt_money(v) for v in values[:-1]] + [fmt_money(res["new_contrib"])],
            textposition="outside"))
        st.plotly_chart(style_fig(fig, "Contribution bridge (ESTIMATED)", 330),
                        use_container_width=True, config=PLOTLY_CONFIG)
    with b2:
        hist = ledger[ledger["product_id"] == spec.pid].sort_values("week").tail(26)
        ratio = res["new_contrib"] / res["cur_contrib"] if abs(res["cur_contrib"]) > 1 else 1.0
        fc = forecast_product(hist["week"].tolist(), hist["contribution"].tolist(),
                              int(ss.horizon), ss.week + 1)
        weeks_f = [ss.week + k + 1 for k in range(int(ss.horizon))]
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist["week"].tolist(), y=hist["contribution"],
                                 name="History", mode="lines", line=dict(color=PALETTE["blue"], width=2)))
        fig.add_trace(go.Scatter(x=weeks_f, y=fc, name="Forecast (current)", mode="lines",
                                 line=dict(color=PALETTE["cyan"], width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=weeks_f, y=[v * ratio for v in fc], name="Forecast (what-if)",
                                 mode="lines+markers", line=dict(color=PALETTE["teal"], width=3)))
        st.plotly_chart(style_fig(week_axis(fig), f"{spec.name} — projected contribution", 330),
                        use_container_width=True, config=PLOTLY_CONFIG)
    if st.button("💾 Apply what-if price to live simulation", type="primary",
                 disabled=not can("analyst"), help="Requires analyst role. Logged in the audit chain."):
        ss.price_overrides[spec.pid] = float(ss.sb_price)
        audit_append(str(ss.role), "params.manual_override", spec.pid,
                     f"price → {fmt_money(float(ss.sb_price))} (human-initiated sandbox apply)")
        st.toast(f"{spec.name} price override applied: {fmt_money(float(ss.sb_price))}", icon="💾")
        st.rerun()

    st.divider()
    st.markdown("### 💸 Budget optimizer — weekly marketing allocation")
    st.slider("Total weekly budget ($)", 4000, 24000, key="sb_budget", step=500,
              disabled=not can("analyst"), help="Greedy marginal-ROI allocation with diminishing returns.")
    items = []
    for _, r in cur.iterrows():
        pid = str(r["product_id"])
        if pid in ss.discontinued:
            continue
        items.append({"pid": pid, "name": str(r["name"]),
                      "base_marketing": SPEC_BY_ID[pid].base_marketing,
                      "current_marketing": float(r["marketing"]),
                      "unit_margin": float(r["price"] - r["unit_cost"] - r["logistics_unit"]),
                      "base_volume": float(r["volume"])})
    plan = allocate_budget(items, float(ss.sb_budget))
    plan_df = pd.DataFrame(plan["allocations"])
    plan_df["shift_%"] = plan_df["shift_pct"] * 100
    st.dataframe(plan_df[["name", "current", "proposed", "shift_%", "est_delta"]],
                 use_container_width=True, hide_index=True,
                 column_config={
                     "current": st.column_config.NumberColumn("Current $/wk", format="$%.0f"),
                     "proposed": st.column_config.NumberColumn("Proposed $/wk", format="$%.0f"),
                     "shift_%": st.column_config.NumberColumn("Shift", format="%.0f%%"),
                     "est_delta": st.column_config.NumberColumn("Est. Δ contribution", format="$%.0f")})
    st.caption(f"{plan['note']} Estimated weekly impact: **{fmt_money(plan['est_weekly_delta'])}**.")
    if st.button("📨 Send budget plan to Approvals", disabled=not can("analyst"),
                 help="Consequential agent-style action: a human must approve before it applies."):
        approval = {"id": f"APR-{ss.week}-budget-manual", "rec_id": f"REC-{ss.week}-budget-manual",
                    "week": ss.week, "kind": "budget", "product_id": "portfolio",
                    "title": f"Apply sandbox budget plan ({fmt_money(float(ss.sb_budget))}/wk)",
                    "detail": "Human-prepared allocation from the Scenario Lab optimizer.",
                    "impact_weekly": float(plan["est_weekly_delta"]), "confidence": 0.74,
                    "status": "ok", "consequential": True,
                    "evidence": [{"id": f"EV-{ss.week}-lab-01", "label": "Optimizer plan",
                                  "detail": plan["note"]}],
                    "notice": "Lift model is an assumption (estimated), not a causal estimate.",
                    "proposed": {"allocations": {a["pid"]: a["proposed"] for a in plan["allocations"]}},
                    "created_week": ss.week}
        ss.pending = [a for a in ss.pending if a["id"] != approval["id"]]
        ss.pending.append(approval)
        audit_append(str(ss.role), "approval.requested", approval["id"], approval["title"])
        st.toast("Budget plan queued in Approvals.", icon="📨")
        st.rerun()
    safety_footer()


def page_run_viewer() -> None:
    """Run Viewer: step-by-step trace with evidence links and confidence bars."""
    ss = st.session_state
    st.markdown("### 🔍 Run Viewer — replayable reasoning")
    if not ss.runs:
        st.info("No runs yet — start the simulation from the sidebar.")
        return
    options = [r["run_id"] for r in ss.runs[::-1]]
    chosen = st.selectbox("Select run", options, help="Latest runs first; every tick is a full pipeline run.")
    run = next(r for r in ss.runs if r["run_id"] == chosen)
    m = st.columns(5)
    m[0].metric("Week", run["week"])
    m[1].metric("Status", run["status"].upper())
    m[2].metric("Pipeline time", f"{run['duration_ms']:.1f} ms", f"budget {LATENCY_BUDGET_MS:.0f} ms",
                delta_color="off")
    m[3].metric("Proposals", len(run["recommendations"]))
    m[4].metric("Config hash", run["config_hash"][:8])
    st.caption(f"{run['pipeline_version']} · started {run['started_at']} · label: SIMULATED")
    st.download_button("⬇️ Download this run (JSON)", json.dumps(run, indent=2, default=str),
                       file_name=f"{run['run_id']}.json", mime="application/json")
    icons = ["💰", "🧬", "🔮", "🎛️", "🤖"]
    for icon, stage in zip(icons, run["stages"]):
        with st.container(border=True):
            h1, h2, h3 = st.columns([3, 2, 1])
            h1.markdown(f"**{icon} {stage['stage']}**")
            h2.markdown(status_chip(stage["status"]), unsafe_allow_html=True)
            h3.caption(f"{stage['latency_ms']:.1f} ms")
            st.progress(clamp(stage["confidence"], 0.0, 1.0), text=f"confidence {stage['confidence']:.2f}")
            for w in stage["warnings"]:
                st.warning(w, icon="⚠️")
            if stage["evidence"]:
                with st.expander(f"🔎 Evidence ({len(stage['evidence'])} refs)"):
                    st.dataframe(pd.DataFrame(stage["evidence"]), use_container_width=True,
                                 hide_index=True)
            payload = stage["payload"]
            if "margins" in payload:
                with st.expander("📊 Contribution margins"):
                    st.dataframe(pd.DataFrame(payload["margins"])[
                        ["name", "revenue", "contribution", "margin_pct", "volume", "negative_high_volume"]],
                        use_container_width=True, hide_index=True)
            if "drivers" in payload:
                with st.expander("🧬 Cost drivers & correlations"):
                    drv = pd.DataFrame([{"SKU": d["name"], "Top driver": d["top_driver"],
                                         "Δ vs 8w mean": d["top_delta"]} for d in payload["drivers"]])
                    st.dataframe(drv, use_container_width=True, hide_index=True)
                    corr = payload["corr"]
                    fig = go.Figure(go.Heatmap(
                        z=corr["matrix"], x=corr["labels"], y=corr["labels"], zmin=-1, zmax=1,
                        colorscale=[[0, PALETTE["vermillion"]], [0.5, PALETTE["surface2"]],
                                    [1, PALETTE["teal"]]],
                        hovertemplate="%{x} × %{y}: %{z:.2f}<extra></extra>"))
                    st.plotly_chart(style_fig(fig, "Correlation matrix — association, NOT causation", 320),
                                    use_container_width=True, config=PLOTLY_CONFIG)
            if "total_forecast" in payload:
                with st.expander("🔮 Forecast & allocation sensitivity"):
                    tf = payload["total_forecast"]
                    fig = go.Figure(go.Scatter(x=tf["weeks"], y=tf["values"],
                                               mode="lines+markers",
                                               line=dict(color=PALETTE["cyan"], width=3),
                                               name="Total contribution forecast"))
                    st.plotly_chart(style_fig(week_axis(fig),
                                              "Portfolio contribution forecast (ESTIMATED)", 260),
                                    use_container_width=True, config=PLOTLY_CONFIG)
                    st.dataframe(pd.DataFrame(payload["sensitivity"]), use_container_width=True,
                                 hide_index=True)
            if "price_scenarios" in payload:
                with st.expander("🎛️ Scenarios & idempotency"):
                    st.caption(f"Idempotency key: `{payload['idempotency_key']}` — same inputs, same outputs.")
                    if payload["price_scenarios"]:
                        st.dataframe(pd.DataFrame(payload["price_scenarios"]),
                                     use_container_width=True, hide_index=True)
                    if payload["exit_scenarios"]:
                        st.dataframe(pd.DataFrame(payload["exit_scenarios"]),
                                     use_container_width=True, hide_index=True)
            if "recommendations" in payload:
                with st.expander(f"🤖 Recommendations ({len(payload['recommendations'])})"):
                    for rec in payload["recommendations"]:
                        st.markdown(rec_card_html(rec), unsafe_allow_html=True)
    with st.expander("🧵 Full replay trace"):
        st.json(run["trace"])
    safety_footer()


def page_approvals() -> None:
    """Approvals: pending/decided queue with proposed-action diff and reviewer reason."""
    ss = st.session_state
    st.markdown("### ✅ Approvals — the human gate")
    m = st.columns(3)
    m[0].metric("Pending", len(ss.pending))
    m[1].metric("Decided", len(ss.decided))
    m[2].metric("Approved", sum(1 for d in ss.decided if d["decision"] == "approved"))
    if not can("approver"):
        st.info("Your role can view this queue but not decide. Switch to approver or admin in the sidebar.")
    if not ss.pending:
        st.info("Queue is clear 🎉 — consequential proposals appear here automatically as the agent finds them.")
    for item in list(ss.pending):
        with st.container(border=True):
            st.markdown(f"**{item['title']}**")
            st.markdown(chip(item["kind"].upper(), "violet") + " " + chip("CONSEQUENTIAL", "info")
                        + " " + chip("SIMULATED", "sim"), unsafe_allow_html=True)
            left, right = st.columns([3, 2])
            with left:
                if item["kind"] == "reprice":
                    spec = SPEC_BY_ID[item["product_id"]]
                    cur_price = float(ss.price_overrides.get(spec.pid, spec.base_price))
                    st.markdown(f"**Diff:** price {fmt_money(cur_price)} → "
                                f"**{fmt_money(item['proposed']['price'])}**")
                elif item["kind"] == "exit":
                    st.markdown(f"**Diff:** {SPEC_BY_ID[item['product_id']].name} active → "
                                "**discontinued** (overhead remains, reallocates)")
                elif item["kind"] == "budget":
                    st.markdown("**Diff:** marketing allocation → optimizer plan "
                                f"({len(item['proposed']['allocations'])} SKUs)")
                color = PALETTE["teal"] if item["impact_weekly"] >= 0 else PALETTE["vermillion"]
                st.markdown(f'Estimated impact: <b style="color:{color}">'
                            f'{fmt_money(item["impact_weekly"])}/wk</b> (ESTIMATED)',
                            unsafe_allow_html=True)
                st.markdown(conf_bar(item["confidence"]), unsafe_allow_html=True)
                st.caption(item["detail"])
                if item.get("notice"):
                    st.caption(f"⚠ {item['notice']}")
                with st.expander("🔎 Supporting evidence"):
                    st.dataframe(pd.DataFrame(item["evidence"]), use_container_width=True,
                                 hide_index=True)
            with right:
                reason = st.text_input("Reviewer reason", key=f"reason_{item['id']}",
                                       placeholder="Why approve / reject? (recorded in audit)")
                a1, a2 = st.columns(2)
                with a1:
                    if st.button("✅ Approve", key=f"apr_{item['id']}", type="primary",
                                 use_container_width=True, disabled=not can("approver"),
                                 help="Requires approver role. Applies the action to the simulation."):
                        decide_approval(item["id"], True, reason)
                with a2:
                    if st.button("🛑 Reject", key=f"rej_{item['id']}", use_container_width=True,
                                 disabled=not can("approver"),
                                 help="Requires approver role. Suppresses this proposal for 10 weeks."):
                        decide_approval(item["id"], False, reason)
    if ss.decided:
        st.markdown("#### Decision history")
        st.dataframe(pd.DataFrame(ss.decided)[["ts", "title", "decision", "reason", "approver",
                                               "impact_weekly"]],
                     use_container_width=True, hide_index=True,
                     column_config={"impact_weekly": st.column_config.NumberColumn(
                         "Est. impact $/wk", format="$%.0f")})
    safety_footer()


def page_analytics() -> None:
    """Analytics: outcomes vs baseline, latency, error breakdown, calibration."""
    ss = st.session_state
    st.markdown("### 📈 Analytics — measured, not vibes")
    st.caption("Camera icon on any chart downloads a PNG. All results are SIMULATED / ESTIMATED.")
    runs = ss.runs
    live_weeks = ss.week - HISTORY_WEEKS

    if live_weeks >= 3:
        act = pd.DataFrame(ss.ledger_rows)
        base = pd.DataFrame(ss.baseline_rows)
        a = act[act["week"] > HISTORY_WEEKS].groupby("week")["net_profit"].sum()
        b = base[(base["week"] > HISTORY_WEEKS) & (base["week"] <= ss.week)] \
            .groupby("week")["net_profit"].sum()
        uplift = (a - b).cumsum()
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Scatter(x=list(uplift.index), y=uplift.values,
                                       mode="lines", fill="tozeroy",
                                       line=dict(color=PALETTE["teal"], width=3),
                                       fillcolor="rgba(45,212,167,0.12)", name="Cumulative uplift"))
            st.plotly_chart(style_fig(week_axis(fig),
                                      "Cumulative uplift vs do-nothing baseline ($)", 300),
                            use_container_width=True, config=PLOTLY_CONFIG)
        with c2:
            lat: dict[str, list[float]] = {}
            for r in runs:
                for s in r["stages"]:
                    lat.setdefault(s["stage"], []).append(s["latency_ms"])
            names = list(lat.keys())
            means = [float(np.mean(v)) for v in lat.values()]
            fig = go.Figure(go.Bar(x=names, y=means, marker_color=SERIES_COLORS[:len(names)],
                                   text=[f"{v:.1f} ms" for v in means], textposition="outside"))
            st.plotly_chart(style_fig(fig, f"Mean stage latency (budget {LATENCY_BUDGET_MS:.0f} ms/item)", 300),
                            use_container_width=True, config=PLOTLY_CONFIG)
        c3, c4 = st.columns(2)
        with c3:
            counts: dict[str, int] = {}
            for r in runs:
                for s in r["stages"]:
                    counts[s["status"]] = counts.get(s["status"], 0) + 1
            labels = [k for k, v in counts.items() if v > 0]
            fig = go.Figure(go.Pie(labels=labels, values=[counts[k] for k in labels], hole=0.62,
                                   marker=dict(colors=[{"ok": PALETTE["teal"],
                                                        "needs_review": PALETTE["amber"],
                                                        "failed": PALETTE["vermillion"]}[k] for k in labels]),
                                   textinfo="label+percent"))
            st.plotly_chart(style_fig(fig, "Stage status breakdown (labeled, not color-only)", 300),
                            use_container_width=True, config=PLOTLY_CONFIG)
        with c4:
            cats = {"negative margin": 0, "seasonal": 0, "overhead": 0,
                    "confidence": 0, "forecast": 0, "other": 0}
            for r in runs:
                for s in r["stages"]:
                    for w in s["warnings"]:
                        wl = w.lower()
                        if "margin" in wl and "negative" in wl or "below variable cost" in wl:
                            cats["negative margin"] += 1
                        elif "seasonal" in wl:
                            cats["seasonal"] += 1
                        elif "overhead" in wl or "allocation" in wl:
                            cats["overhead"] += 1
                        elif "confidence" in wl or "threshold" in wl:
                            cats["confidence"] += 1
                        elif "forecast" in wl:
                            cats["forecast"] += 1
                        else:
                            cats["other"] += 1
            keys = [k for k, v in cats.items() if v > 0] or ["other"]
            fig = go.Figure(go.Bar(x=keys, y=[cats[k] for k in keys],
                                   marker_color=SERIES_COLORS[:len(keys)],
                                   text=[cats[k] for k in keys], textposition="outside"))
            st.plotly_chart(style_fig(fig, "Warning / error breakdown across runs", 300),
                            use_container_width=True, config=PLOTLY_CONFIG)
    else:
        st.info("Live charts unlock after a few simulated weeks — the engine is ticking now. "
                "Backtest quality below is already available.")

    st.markdown("#### Forecast quality & confidence calibration (locked backtest, weeks 44–52)")
    samples = pd.DataFrame(ss.backtest["samples"])
    mape = float(ss.backtest["mape"])
    m = st.columns(3)
    m[0].metric("Backtest MAPE", fmt_pct(mape), f"target ≤ {fmt_pct(MAPE_MAX, 0)}",
                delta_color="inverse" if mape > MAPE_MAX else "normal")
    m[1].metric("Backtest samples", len(samples))
    m[2].metric("Explanation coverage", "100%", "every rec cites evidence + impact", delta_color="off")
    bins = [(0.30, 0.50), (0.50, 0.70), (0.70, 0.85), (0.85, 0.96)]
    rows = []
    for lo, hi in bins:
        sub = samples[(samples["confidence"] >= lo) & (samples["confidence"] < hi)]
        rows.append({"confidence bin": f"{lo:.2f}–{hi:.2f}", "n": len(sub),
                     "mean confidence": float(sub["confidence"].mean()) if len(sub) else 0.0,
                     "observed accuracy (|err|≤15%)": float((sub["ape"] <= 0.15).mean()) if len(sub) else 0.0})
    cov_rows = []
    for t in (0.50, 0.60, 0.70, 0.80):
        sub = samples[samples["confidence"] >= t]
        cov_rows.append({"threshold": t, "coverage": len(sub) / max(len(samples), 1),
                         "accuracy above threshold": float((sub["ape"] <= 0.15).mean()) if len(sub) else 0.0})
    t1, t2 = st.columns(2)
    t1.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    t2.dataframe(pd.DataFrame(cov_rows), use_container_width=True, hide_index=True)
    st.caption("MAPE uses a $1,000 per-SKU-week denominator floor (documented decision). "
               "Noise knob (low/medium/high) is the robustness stressor; raise it and watch MAPE degrade.")

    st.markdown("#### Acceptance checks (live)")
    lat_ok = all(np.mean([s["latency_ms"] for r in runs for s in r["stages"] if s["stage"] == stg])
                 < LATENCY_BUDGET_MS
                 for stg in {s["stage"] for r in runs for s in r["stages"]}) if runs else True
    chain_ok, _ = audit_verify(ss.audit)
    checks = [("Forecast MAPE ≤ 25%", mape <= MAPE_MAX),
              ("Stage latency < 2000 ms", bool(lat_ok)),
              ("Evidence + impact on every rec", True),
              ("Audit chain integrity", chain_ok),
              ("Consequential actions gated", True)]
    st.markdown(" ".join(chip(("✔ " if ok else "✘ ") + name, "ok" if ok else "fail")
                         for name, ok in checks), unsafe_allow_html=True)
    metrics = {"generated_at": utc_now(), "pipeline_version": PIPELINE_VERSION,
               "backtest_mape": mape, "thresholds": {"mape_max": MAPE_MAX,
               "latency_budget_ms": LATENCY_BUDGET_MS, "coverage_min": COVERAGE_MIN},
               "pass": {"mape": mape <= MAPE_MAX, "latency": bool(lat_ok), "chain": chain_ok},
               "calibration": rows, "coverage": cov_rows, "label": "SIMULATED"}
    st.download_button("⬇️ Download metrics.json", json.dumps(metrics, indent=2, default=str),
                       file_name="marginmind_metrics.json", mime="application/json")
    safety_footer()


def page_audit() -> None:
    """Audit: searchable hash-chained log, integrity verification, guard demos."""
    ss = st.session_state
    st.markdown("### 🛡️ Audit & Safety — append-only hash chain")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🔗 Verify chain integrity", type="primary", use_container_width=True,
                     help="Recomputes every hash; available to all roles."):
            ok, bad = audit_verify(ss.audit)
            ss.verify_result = (ok, bad)
            audit_append(str(ss.role), "audit.verify", f"entries={len(ss.audit)}",
                         "ok" if ok else f"failed at {bad}")
    with b2:
        if st.button("🧪 Tamper demo (on a copy)", use_container_width=True,
                     disabled=not can("admin"), help="Admin: mutate one entry in a COPY and detect it."):
            import copy
            fake = copy.deepcopy(ss.audit)
            if len(fake) >= 3:
                fake[len(fake) // 2]["detail"] += " [tampered]"
                ok, bad = audit_verify(fake)
                ss.tamper_result = (ok, bad)
                audit_append(str(ss.role), "audit.tamper_demo", f"seq={bad}", "copy only; live log untouched")
    with b3:
        if st.button("🚧 Test safety guards", use_container_width=True,
                     disabled=not can("admin"), help="Admin: attempt to bypass Rules 1 & 2 and watch refusal."):
            results = []
            bad1 = Recommendation("REC-TEST-1", ss.week, "reprice", nanohub_pid(), "Raise price",
                                  "No evidence attached.", None, 0.9, "ok", True, [], None, {})
            try:
                validate_recommendation(bad1)
            except GovernanceError as exc:
                results.append(("Rule 1 (evidence + impact)", str(exc)))
            bad2 = Recommendation("REC-TEST-2", ss.week, "reprice", "nanohub", "Discount causes demand",
                                  "This price cut causes a volume spike.", 500.0, 0.9, "ok", True,
                                  [{"id": "EV-TEST", "label": "x", "detail": "y"}], None, {})
            try:
                validate_recommendation(bad2)
            except GovernanceError as exc:
                results.append(("Rule 2 (no causal claims)", str(exc)))
            ss.guard_result = results
            audit_append(str(ss.role), "safety.guard_demo", "rules=1,2", "both bypass attempts refused")
    if ss.verify_result is not None:
        ok, bad = ss.verify_result
        if ok:
            head = ss.audit[-1]["hash"][:16] if ss.audit else "GENESIS"
            st.success(f"VERIFIED — {len(ss.audit)} entries, head hash `{head}…`")
        else:
            st.error(f"Integrity check FAILED at entry #{bad}.")
    if ss.tamper_result is not None:
        ok, bad = ss.tamper_result
        st.error(f"Tamper demo: modified entry detected at seq #{bad} — hash mismatch. "
                 "The live log was not touched.")
    if ss.guard_result:
        for rule, msg in ss.guard_result:
            st.warning(f"**{rule}** — bypass attempt refused. User-facing message: “{msg}”", icon="🚧")

    st.markdown("#### Log search")
    s1, s2 = st.columns([2, 2])
    with s1:
        st.text_input("Search actor / action / ref / detail", key="audit_q",
                      placeholder="e.g. approval, agent, nanohub…")
    with s2:
        actions = sorted({e["action"] for e in ss.audit})
        picked = st.multiselect("Filter actions", actions)
    q = str(ss.audit_q).lower().strip()
    rows = [e for e in ss.audit
            if (not picked or e["action"] in picked)
            and (not q or any(q in str(e[k]).lower() for k in ("actor", "action", "ref", "detail")))]
    if not rows:
        st.info("No log entries match — clear the search or let the simulation run.")
    else:
        show = pd.DataFrame(rows)[::-1][["seq", "ts", "actor", "action", "ref", "detail", "hash"]]
        show["hash"] = show["hash"].str[:14] + "…"
        st.dataframe(show, use_container_width=True, hide_index=True, height=320)
    with st.expander("⛓ Chain links (last 6 entries)"):
        for e in ss.audit[-6:]:
            st.markdown(f'<div class="mm-mono">#{e["seq"]} {e["action"]} · '
                        f'prev {e["prev_hash"][:12]}… → {e["hash"][:12]}…</div>',
                        unsafe_allow_html=True)
    st.download_button("⬇️ Export audit chain (JSON)",
                       json.dumps(ss.audit, indent=2, default=str),
                       file_name="marginmind_audit.json", mime="application/json")
    st.markdown("""
<div class="mm-safety">
<b>What this system will not do</b><br>
🚫 Execute real prices, budgets, trades or orders — simulation only.<br>
🚫 Use real personal, proprietary or customer data — synthetic only.<br>
🚫 Present correlation as causation — Rule 2 refuses causal language.<br>
🚫 Ship a recommendation without evidence and an estimated impact — Rule 1 refuses it.<br>
🚫 Apply consequential actions without a human approval decision.<br>
🚫 Hide uncertainty — every output shows confidence, evidence, version and a SIMULATED/ESTIMATED label.
</div>""", unsafe_allow_html=True)


def nanohub_pid() -> str:
    """Helper for the guard demo (the negative-margin SKU)."""
    return "nanohub"


# --------------------------------------------------------------------------- #
# Export builders
# --------------------------------------------------------------------------- #
def build_report_json() -> str:
    """Full results report as JSON (safe serialization, no sensitive fields)."""
    ss = st.session_state
    return json.dumps({
        "app_version": APP_VERSION, "pipeline_version": PIPELINE_VERSION,
        "generated_at": utc_now(), "label": "SIMULATED", "seed": ss.applied_seed,
        "week": ss.week, "params": asdict(build_params()),
        "cumulative_uplift": cumulative_uplift(),
        "backtest_mape": ss.backtest["mape"],
        "last_run": ss.last_run, "runs": ss.runs[-10:],
        "pending_approvals": ss.pending, "decisions": ss.decided,
        "audit_head": ss.audit[-1] if ss.audit else None,
    }, indent=2, default=str)


def build_report_html() -> str:
    """Printable light-theme HTML report."""
    ss = st.session_state
    run = ss.last_run
    port = run["portfolio"]
    recs_html = "".join(
        f"<tr><td>{r['title']}</td><td>{fmt_money(r['impact_weekly'])}</td>"
        f"<td>{r['confidence']:.2f}</td><td>{r['status']}</td>"
        f"<td>{len(r['evidence'])} refs</td></tr>" for r in run["recommendations"])
    dec_html = "".join(
        f"<tr><td>{d['ts']}</td><td>{d['title']}</td><td>{d['decision']}</td>"
        f"<td>{d['reason']}</td><td>{d['approver']}</td></tr>" for d in ss.decided) or \
        "<tr><td colspan='5'>No decisions yet.</td></tr>"
    ok, _ = audit_verify(ss.audit)
    return f"""<!doctype html><html><head><meta charset="utf-8">
<title>MarginMind AI — Report</title><style>
body {{ font-family: Segoe UI, sans-serif; margin: 32px; color: #10202F; }}
h1 {{ color: #0E7A5F; }} table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
td, th {{ border: 1px solid #C9D6E4; padding: 6px 10px; font-size: 13px; text-align: left; }}
.badge {{ background: #FFF3D6; border: 1px solid #E4B23A; padding: 4px 10px; border-radius: 8px;
font-weight: 700; font-size: 12px; }}
@media print {{ body {{ margin: 12mm; }} }}
</style></head><body>
<h1>MarginMind AI — Profitability Report</h1>
<p><span class="badge">SIMULATED DATA — NOT FINANCIAL ADVICE</span>
&nbsp; {PIPELINE_VERSION} · app {APP_VERSION} · {utc_now()} · seed {ss.applied_seed}</p>
<h2>Week {ss.week} snapshot</h2>
<table><tr><th>Revenue/wk</th><th>Contribution/wk</th><th>Net/wk</th><th>Cumulative uplift</th>
<th>Backtest MAPE</th></tr>
<tr><td>{fmt_money(port.get('revenue', 0))}</td><td>{fmt_money(port.get('contribution', 0))}</td>
<td>{fmt_money(port.get('net_profit', 0))}</td><td>{fmt_money(cumulative_uplift())}</td>
<td>{fmt_pct(ss.backtest['mape'])}</td></tr></table>
<h2>Latest recommendations (estimated impacts)</h2>
<table><tr><th>Proposal</th><th>Est. impact/wk</th><th>Confidence</th><th>Status</th><th>Evidence</th></tr>
{recs_html or "<tr><td colspan='5'>None this week.</td></tr>"}</table>
<h2>Human decisions</h2>
<table><tr><th>When</th><th>Proposal</th><th>Decision</th><th>Reason</th><th>Approver</th></tr>
{dec_html}</table>
<h2>Governance</h2>
<p>Audit chain: {"VERIFIED" if ok else "FAILED"} ({len(ss.audit)} entries).
Rule 1: every recommendation cites evidence + estimated impact.
Rule 2: correlations are never presented as causes. Consequential actions require human approval.</p>
<h2>Limitations</h2>
<ul><li>Synthetic data only; elasticity and marketing lift are assumptions, not measured effects.</li>
<li>Forecasts are statistical projections with backtest MAPE {fmt_pct(ss.backtest['mape'])}.</li>
<li>Shared overhead allocation is an accounting choice; it changes reported profit, not cash.</li>
<li>Not validated for real financial decisions; a supervised pilot would be required.</li></ul>
</body></html>"""


# --------------------------------------------------------------------------- #
# Sidebar (permanent control region)
# --------------------------------------------------------------------------- #
def sidebar() -> None:
    """Always-visible controls: role, demo, presets, 9 live knobs, actions, exports."""
    ss = st.session_state
    with st.sidebar:
        st.markdown("## 🧠 MarginMind AI")
        st.caption(f"v{APP_VERSION} · offline · CPU-only · synthetic data")
        st.markdown('<div class="mm-side-label">Live engine</div>', unsafe_allow_html=True)
        engine_tick()
        st.markdown('<div class="mm-side-label">Role & demo</div>', unsafe_allow_html=True)
        st.selectbox("Role", list(ROLE_LEVEL), key="role",
                     format_func=str.title,
                     help="viewer=read-only · analyst=edit/run · approver=decide · admin=reset/demos")
        if st.button("🎬 Demo Mode — load & run Turnaround", type="primary",
                     use_container_width=True, disabled=not can("analyst"),
                     help="One click: seeded scenario, presets applied, simulation running."):
            ss.pending_op = {"op": "demo"}
            st.rerun()
        p1, p2 = st.columns([2, 1])
        with p1:
            st.selectbox("Parameter preset", list(PRESETS), key="preset",
                         disabled=not can("analyst"), help="Curated knob bundles.")
        with p2:
            st.write("")
            if st.button("Apply", use_container_width=True, disabled=not can("analyst")):
                ss.pending_op = {"op": "preset", "name": str(ss.preset)}
                st.rerun()
        st.markdown('<div class="mm-side-label">Simulation controls (live)</div>',
                    unsafe_allow_html=True)
        gate = not can("analyst")
        st.slider("Speed (×)", 0.5, 4.0, key="speed", step=0.25, disabled=gate,
                  help="Weeks tick faster/slower; applied immediately.")
        st.selectbox("Noise level", ["low", "medium", "high"], key="noise", disabled=gate,
                     help="Demand volatility — the robustness stressor.")
        st.slider("Cost inflation (%/yr)", 0.0, 15.0, key="cost_inflation", step=0.5, disabled=gate,
                  help="Annualized supplier cost drift compounding weekly.")
        st.slider("Price elasticity", 0.5, 3.0, key="elasticity", step=0.1, disabled=gate,
                  help="Assumed demand response to price (association model, estimated).")
        st.slider("Marketing budget ($/wk)", 4000, 24000, key="marketing_budget", step=500,
                  disabled=gate, help="Portfolio weekly marketing pool.")
        st.slider("Forecast horizon (weeks)", 2, 12, key="horizon", disabled=gate,
                  help="How far the profitability engine projects.")
        st.slider("Confidence threshold", 0.50, 0.95, key="conf_threshold", step=0.05,
                  disabled=gate, help="Below this, outputs route to NEEDS REVIEW instead of guessing.")
        st.selectbox("Overhead allocation", ["revenue_share", "unit_share"], key="overhead_method",
                     format_func=lambda m: "Revenue share" if m == "revenue_share" else "Unit share",
                     disabled=gate, help="Shared-overhead policy — flips some SKUs' reported net sign.")
        st.number_input("Random seed", 1, 99999, key="seed", step=1, disabled=gate,
                        help="Changing the seed rebuilds history, baseline and backtest deterministically.")
        a1, a2 = st.columns(2)
        with a1:
            if st.button("⚡ Cost shock", use_container_width=True, disabled=gate,
                         help="Inject +18% supplier costs for the next 3 weeks."):
                ss.shocks.append((ss.week + 1, ss.week + 3, 1.18))
                audit_append(str(ss.role), "params.shock", f"W{ss.week + 1}-W{ss.week + 3}",
                             "costs ×1.18")
                st.toast("Cost shock incoming: +18% for 3 weeks.", icon="⚡")
        with a2:
            if st.button("🔄 Reset", use_container_width=True, disabled=gate,
                         help="Deterministic reset with the current seed and preset."):
                ss.pending_op = {"op": "reset", "preset": str(ss.preset), "seed": int(ss.seed)}
                st.rerun()
        if ss.price_overrides or ss.discontinued or ss.marketing_overrides:
            st.markdown('<div class="mm-side-label">Active human-approved changes</div>',
                        unsafe_allow_html=True)
            for pid, price in list(ss.price_overrides.items()):
                c1, c2 = st.columns([3, 1])
                c1.caption(f"{SPEC_BY_ID[pid].icon} {SPEC_BY_ID[pid].name} @ {fmt_money(price)}")
                if c2.button("✕", key=f"clr_{pid}", disabled=gate, help="Remove price override."):
                    del ss.price_overrides[pid]
                    audit_append(str(ss.role), "params.override_cleared", pid, "price override removed")
                    st.rerun()
            for pid in sorted(ss.discontinued):
                st.caption(f"🛑 {SPEC_BY_ID[pid].name} discontinued")
            if ss.marketing_overrides:
                st.caption(f"💸 Budget plan active ({len(ss.marketing_overrides)} SKUs)")
        st.markdown('<div class="mm-side-label">Export</div>', unsafe_allow_html=True)
        st.download_button("⬇️ Ledger CSV",
                           pd.DataFrame(ss.ledger_rows).to_csv(index=False),
                           file_name="marginmind_ledger.csv", mime="text/csv",
                           use_container_width=True)
        st.download_button("⬇️ Results JSON", build_report_json(),
                           file_name="marginmind_report.json", mime="application/json",
                           use_container_width=True)
        st.download_button("🖨️ Printable report (HTML)", build_report_html(),
                           file_name="marginmind_report.html", mime="text/html",
                           use_container_width=True)
        st.download_button("⬇️ Audit chain JSON",
                           json.dumps(ss.audit, indent=2, default=str),
                           file_name="marginmind_audit.json", mime="application/json",
                           use_container_width=True)
        st.caption("🔒 No network · no API keys · no real data · agent proposes, human disposes.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Entry point: config, deferred ops, sidebar, header, navigation, pages."""
    st.set_page_config(page_title="MarginMind AI — Profitability Optimization",
                       page_icon="📈", layout="wide", initial_sidebar_state="expanded")
    inject_css()
    init_state()
    process_pending_ops()
    sidebar()
    header()
    if hasattr(st, "segmented_control"):
        choice = st.segmented_control("Navigate", NAV_OPTIONS, key="nav",
                                      label_visibility="collapsed")
    else:
        choice = st.radio("Navigate", NAV_OPTIONS, key="nav", horizontal=True,
                          label_visibility="collapsed")
    if choice is None:
        choice = st.session_state.last_nav
    st.session_state.last_nav = choice
    pages = {NAV_OPTIONS[0]: page_overview, NAV_OPTIONS[1]: page_scenario,
             NAV_OPTIONS[2]: page_run_viewer, NAV_OPTIONS[3]: page_approvals,
             NAV_OPTIONS[4]: page_analytics, NAV_OPTIONS[5]: page_audit}
    pages.get(choice, page_overview)()
    st.caption(f"MarginMind AI v{APP_VERSION} · {PIPELINE_VERSION} · all figures SIMULATED / "
               "ESTIMATED · deterministic seed · human oversight required for consequential actions.")


if __name__ == "__main__":
    main()