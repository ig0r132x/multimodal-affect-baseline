# Notebooks

Exploratory work only. Anything that produces a number for the README or the
technical report belongs in `src/mab/` with a config and a run log, so it can be
re-run from a clean clone.

Install the extra first: `uv sync --extra notebooks`.

| Notebook | Purpose | Status |
|---|---|---|
| `01_eda.ipynb` | E0: clips per emotion, actor and intensity; face detection rate; feature distributions | planned |
| `02_error_analysis.ipynb` | Where the models fail, and which cues separate the confusable pairs | planned |

Clear outputs before committing — notebook outputs may contain frames from the
datasets, and no face images are published in this repository.
