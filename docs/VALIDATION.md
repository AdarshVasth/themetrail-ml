# Verification record — 2026-12-02

Verified on Linux / Python 3.12.16. Exact installed versions are pinned in `requirements-tested.txt`: scikit-learn 1.9.1, Streamlit 1.68.0, NumPy 2.5.5, pandas 3.1.2 and pytest 9.2.0.

Performed:

- Actual count-vocabulary and LDA fitting on 160 original training notes, then projection/evaluation on 40 held-out recombined notes using `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python evaluate.py`. Full measured results are in `data/metrics.json`.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q`: **12 passed**. Checks cover deterministic/disjoint full notes, fitting inputs containing only training strings, learned components and data-dependent projections, unknown-only inputs never calling LDA transform, token coverage, unchanged vocabulary/components during inference, invalid text/topic controls, evaluation label-permutation invariance, unknown evaluation counts and Streamlit interactions.
- `python -m pip check`: no broken requirements.
- `python -m compileall -q corpus.py topics.py app.py evaluate.py tests`: passed.
- Started Streamlit on loopback; `/_stcore/health` returned **HTTP 200, ok**; terminated the server afterward.

Not performed: manual browser visual audit, public deployment, real-corpus evaluation, independent natural-language test collection, repeated-seed study, uncertainty calibration, significance testing or Windows/macOS execution. Individual sentence fragments are reused between train and test, so ARI=1.0 is a simple recombination result, not evidence of real semantic accuracy. AppTest checks Python-side interface behavior; the health probe confirms server startup.
