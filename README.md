# Observability Limits and Physics-Constrained Bayesian Estimation of Flow Rate in Multi-Path Ultrasonic Flow Meters

Thesis project report, Muhammed Fawzan (Roll No. PH20B008), June 2026.

- `thesis_pdf/thesis.pdf` — the thesis. `thesis.tex` is the main LaTeX file; `build_tex.py` regenerates `body.tex`, `abstract.tex` and `references.tex` from `thesis_export.md`. Compile with `tectonic thesis.tex`.
- `breakdown/` — model and experiments: exact Bayesian estimator (`bayes_ufm.py`, `ufm_core.py`), null-field and series tests, Bayesian PINN (`bpinn_series.py`), real-data test and recalibration (`real_data_test.py`, `recalibrate.py`), their JSON results and figures (`fig/`).
- `breakdown/real_data/` — published KTH bend-flow profiles used in the real-data test.
- Earlier drafts of the report are the two PDFs in the top folder.
