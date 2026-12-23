"""Small end-to-end example on the synthetic files: clock columns, one LightGBM fit, RMSE.

The RMSE describes the synthetic files only. It says nothing about the scores of the paper.
Run from the repository root: python paper/synthetic/run_example.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src_v3.build_nm_clocks_v73 import FEATURES, clocks, load_dep

DATA = HERE / "data"
log = logging.getLogger(__name__)


def build_table(paths: list[Path]) -> pd.DataFrame:
    """Five NM clock columns, the schedule term and the airport of each departure."""
    dep = load_dep(paths, ["TAXITIME_SEC_mvt"])
    x = clocks(dep).assign(sched=(dep["MVT_TIME_UTC_mvt"] - dep["SCHED_TIME_UTC_mvt"]).dt.total_seconds().values,
                           airport=pd.Categorical(dep["ADEP_mvt"], categories=sorted(dep["ADEP_mvt"].unique())))
    return x.assign(y=dep["TAXITIME_SEC_mvt"].values)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    train = build_table(sorted((DATA / "training").glob("training_*.parquet")))
    rank = build_table([DATA / "submission" / "ranking.parquet"])
    truth = rank[["MVT_ID_mvt"]].merge(pd.read_parquet(DATA / "submission" / "synthetic_truth.parquet"), on="MVT_ID_mvt")
    cols = [*FEATURES, "sched", "airport"]
    model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, random_state=0, verbose=-1)
    fit = train[train["y"] <= 7200]            # a few labels near 24 h would dominate a set this small
    model.fit(fit[cols], fit["y"])
    y = truth["TAXITIME_SEC_mvt"].to_numpy()
    predictions = {"median of the training labels": np.full(len(y), train["y"].median()), "LightGBM": model.predict(rank[cols])}
    for name, p in predictions.items():
        log.info("%s: RMSE %.1f s on %d synthetic departures", name, np.sqrt(np.mean((p - y) ** 2)), len(y))


if __name__ == "__main__":
    main()
