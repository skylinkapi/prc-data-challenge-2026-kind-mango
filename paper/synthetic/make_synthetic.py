"""Synthetic stand-in for the challenge files of the PRC Data Challenge 2026.

The challenge data are not public yet. This script writes files with the same names, columns and blanked
fields, so that a reader can run the table builders of `src_v3` without them. Every value is drawn from a
random generator with fixed, round parameters. The script reads no challenge file, and no row
describes a real flight. The files show the format and the label classes of the paper. They do not give the
scores of the paper.

Usage: python paper/synthetic/make_synthetic.py [--out DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2026
ROWS_PER_AIRPORT_MONTH = 100          # movements; about half are departures
SHARE_NM = 0.95                       # movements with an NM flight record
# airport: (typical taxi-out in s, share of departures that report the schedule as off-block, runways)
AIRPORTS = {
    "EDDF": (840, 0.0, ["07C", "18", "25C"]), "EDDM": (780, 0.0, ["08R", "26L"]),
    "EGLL": (1200, 0.0, ["09R", "27L", "27R"]), "EHAM": (840, 0.0, ["18L", "24", "36L"]),
    "LEBL": (900, 0.0, ["06R", "24L"]), "LEMD": (960, 0.0, ["14L", "36L", "36R"]),
    "LFPG": (900, 0.0, ["08L", "26R", "27L"]), "LIRF": (900, 0.20, ["07", "25"]),
    "LSZH": (780, 0.0, ["16", "28", "32"]), "LTFM": (1020, 0.0, ["17L", "35R"]),
}
OTHER = ["LOWW", "EKCH", "EIDW", "LPPT", "EPWA", "ESSA", "LGAV", "LKPR"]
TYPES = [("A320", "M"), ("A21N", "M"), ("B738", "M"), ("E190", "M"), ("AT76", "M"), ("B77W", "H"), ("A359", "H"), ("A388", "J")]
TYPE_P = [0.26, 0.18, 0.22, 0.12, 0.06, 0.07, 0.07, 0.02]
SEGMENTS = ["Mainline", "Regional", "Low-Cost", "All-Cargo"]
OPERATORS = [f"SYN{i:02d}" for i in range(20)]
TIMES = ["MVT_TIME_UTC_mvt", "BLOCK_TIME_UTC_mvt", "SCHED_TIME_UTC_mvt", "LOBT_flt", "IOBT_flt", "EOBT_1_flt", "ARVT_1_flt",
         "AOBT_3_flt", "ARVT_3_flt"]


def make_times(rng: np.random.Generator, start: pd.Timestamp, days: int, taxi: int, p_copy: float) -> pd.DataFrame:
    """Phase, schedule, movement, true and reported block time of the movements of one airport."""
    n = ROWS_PER_AIRPORT_MONTH
    dep = rng.random(n) < 0.5
    minute = rng.integers(0, days, n) * 1440 + rng.integers(5 * 60, 22 * 60, n) // 5 * 5
    sched = start + pd.to_timedelta(minute, unit="min")
    true_block = sched + pd.to_timedelta(np.round(rng.gamma(1.5, 600, n) - 300), unit="s")
    taxi_s = np.round(taxi * rng.lognormal(0, 0.3, n)).clip(120, 6000)
    mvt = true_block + pd.to_timedelta(np.where(dep, taxi_s, -np.round(taxi_s * 0.5)), unit="s")
    copy = dep & (rng.random(n) < p_copy) & (mvt > sched)                        # the report repeats the schedule
    block = true_block.where(~copy, sched)
    long_hold = dep & ~copy & (rng.random(n) < 0.002)                            # label above 7,200 s
    block = block.where(~long_hold, mvt - pd.to_timedelta(rng.integers(7300, 20000, n), unit="s"))
    wrong_day = dep & ~copy & ~long_hold & (rng.random(n) < 0.0005)              # label near 24 h
    block = block.where(~wrong_day, block - pd.Timedelta(days=1))
    return pd.DataFrame({"dep": dep, "sched": sched, "mvt": mvt, "true_block": true_block, "block": block})


def make_airport(rng: np.random.Generator, start: pd.Timestamp, days: int, apt: str) -> pd.DataFrame:
    """Movements of one airport and month in the columns of the challenge files."""
    taxi, p_copy, runways = AIRPORTS[apt]
    t = make_times(rng, start, days, taxi, p_copy)
    n, dep = len(t), t["dep"]
    k = rng.choice(len(TYPES), n, p=TYPE_P)
    typ, wake = np.array([x for x, _ in TYPES])[k], np.array([w for _, w in TYPES])[k]
    op = rng.choice(OPERATORS, n)
    flight = [f"{o}{x}" for o, x in zip(op, rng.integers(100, 9999, n))]
    other = rng.choice(OTHER, n)
    adep, ades = np.where(dep, apt, other), np.where(dep, other, apt)
    plan = t["sched"] + pd.to_timedelta(rng.integers(-1, 4, n) * 5, unit="min")
    flown = (t["true_block"] + pd.to_timedelta(rng.normal(0, 150, n), unit="s")).dt.round("min")
    off = plan.where(dep, plan - pd.to_timedelta(rng.integers(60, 180, n), unit="min"))
    aobt = flown.where(dep, flown - pd.to_timedelta(rng.integers(60, 180, n), unit="min"))
    flight_time = pd.Timedelta(minutes=120)
    d = pd.DataFrame({
        "FLIGHT_mvt": flight, "FLIGHT_RULE_mvt": "I", "ADEP_mvt": adep, "ADES_mvt": ades,
        "PHASE_mvt": np.where(dep, "DEP", "ARR"), "MVT_TIME_UTC_mvt": t["mvt"], "BLOCK_TIME_UTC_mvt": t["block"],
        "SCHED_TIME_UTC_mvt": t["sched"], "AIRCRAFT_TYPE_mvt": typ, "RUNWAY_mvt": rng.choice(runways, n),
        "STAND_mvt": [f"{a}{b}" for a, b in zip(rng.choice(list("ABCD"), n), rng.integers(1, 40, n))],
        "TAXITIME_SEC_mvt": (t["mvt"] - t["block"]).dt.total_seconds() * np.where(dep, 1, -1),
        "LOBT_flt": off, "CALLSIGN_flt": flight, "ADEP_flt": adep, "ADES_flt": ades, "ADES_FILED_flt": ades,
        "MARKET_SEGMENT_flt": rng.choice(SEGMENTS, n), "IOBT_flt": off, "FLIGHT_RULE_flt": "I", "FLIGHT_TYPE_flt": "S",
        "AIRCRAFT_TYPE_flt": typ, "WK_TBL_CAT_flt": wake, "AIRCRAFT_OPERATOR_flt": op, "EOBT_1_flt": off,
        "ARVT_1_flt": off + flight_time, "AOBT_3_flt": aobt, "ARVT_3_flt": aobt + flight_time,
    })
    d.loc[rng.random(n) >= SHARE_NM, [c for c in d.columns if c.endswith("_flt")]] = None
    return d


def make_month(rng: np.random.Generator, year: int, m: int) -> pd.DataFrame:
    """Synthetic movements of one month at the ten airports."""
    start, days = pd.Timestamp(year, m, 1, tz="UTC"), pd.Period(f"{year}-{m:02d}").days_in_month
    f = pd.concat([make_airport(rng, start, days, apt) for apt in AIRPORTS], ignore_index=True)
    for c in TIMES:
        f[c] = pd.to_datetime(f[c], utc=True).astype("datetime64[us, UTC]")
    first = (year - 2025) * 10_000_000 + m * 100_000                             # ids of the synthetic files only
    f.insert(0, "MVT_ID_mvt", np.arange(first, first + len(f)))
    f.insert(1, "FLIGHT_ID_mvt", f["MVT_ID_mvt"].where(f["LOBT_flt"].notna()).astype("Int64"))
    return f


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(__file__).parent / "data")
    out = ap.parse_args().out
    rng = np.random.default_rng(SEED)
    for d in (out / "training", out / "submission"):
        d.mkdir(parents=True, exist_ok=True)
    for m in range(1, 13):
        make_month(rng, 2025, m).to_parquet(out / "training" / f"training_2025-{m:02d}-01_synthetic.parquet", index=False)
    rank = pd.concat([make_month(rng, 2026, m) for m in (1, 7)], ignore_index=True)
    dep = rank["PHASE_mvt"] == "DEP"
    truth = rank.loc[dep, ["MVT_ID_mvt", "TAXITIME_SEC_mvt"]]
    rank.loc[dep, "BLOCK_TIME_UTC_mvt"] = pd.NaT                                 # as in the challenge file
    rank.loc[dep, "TAXITIME_SEC_mvt"] = np.nan
    rank.to_parquet(out / "submission" / "ranking.parquet", index=False)
    truth.assign(TAXITIME_SEC_mvt=0.0).to_parquet(out / "submission" / "submitting.parquet", index=False)
    truth.to_parquet(out / "submission" / "synthetic_truth.parquet", index=False)


if __name__ == "__main__":
    main()
