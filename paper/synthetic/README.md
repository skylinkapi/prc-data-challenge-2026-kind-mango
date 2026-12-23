# Synthetic data set

The data of the PRC Data Challenge 2026 are not public yet. The organisers plan to publish them by the end of
Q1 2027. This folder is an open alternative until then.

- **No real flights.** `make_synthetic.py` draws every value from a random generator (seed 2026) with fixed,
  round parameters. It reads no challenge file.
- **Same format.** The files have the names, the columns and the blanked fields of the challenge files.
- **Not for scores.** The files show the format and test the code. They do not reproduce the scores of the paper.

| File in `data/` | Content |
|---|---|
| `training/training_2025-MM-01_synthetic.parquet` | 12 files, 12,000 movements, with labels |
| `submission/ranking.parquet` | 2,000 movements of January and July 2026, departure labels blanked |
| `submission/submitting.parquet` | Template with the departure ids |
| `submission/synthetic_truth.parquet` | The blanked labels, to score a prediction |

## Use

    python paper/synthetic/make_synthetic.py     # rebuilds data/
    python paper/synthetic/run_example.py        # clock columns, one LightGBM fit, RMSE

To run the table builders, use a fresh clone. The copy overwrites `submission/ranking.parquet`.

    mkdir -p training
    cp paper/synthetic/data/training/*.parquet training/
    cp paper/synthetic/data/submission/*.parquet submission/
    python -m src_v3.build_nm_clocks_v73

These nine builders run on the synthetic files without a change: `build_nm_clocks_v73`, `build_lobt_terms`,
`build_arr_artefact`, `build_arr_link_v83`, `build_nm_neighbours_v73`, `build_nm_forward_v85`,
`build_stand_seq_v82`, `build_struct_terms`, `build_clock_bias_v76`. The other builders also need the external
open data (`python -m src_v3.fetch_external`) or earlier tables.
