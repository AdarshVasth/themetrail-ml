# Provenance and reproduction

All notes are generated from 60 original sentence fragments in `corpus.py` and are MIT licensed. No real people, messages, scraped articles or third-party datasets are included.

- `train_notes.csv`: all 160 training notes, with original theme labels and IDs for auditing. Fitting uses **only text**.
- `test_notes.csv`: all 40 held-out notes. Full notes and IDs are disjoint from training, but individual sentence fragments are deliberately reused across partitions. This is a recombination check, not independent natural-language evidence.
- `learned_topics.csv`: actual top words from fitted LDA components. Topic numbers have no fixed semantic names.
- `test_allocations.csv`: actual held-out topic weights, dominant topics and authored evaluation themes. Weights are rounded to six decimals here; metrics use full precision.
- `metrics.json`: measured fixed-corpus evaluation, known/unknown document counts, vocabulary size and fitting passes.

`python evaluate.py` regenerates only these five files. The app/tests generate full notes in memory and never use authored labels, row IDs or audit predictions as training features. Labels are visible in exported CSVs only to make provenance and evaluation inspectable. The entire corpus is intentionally small and easy.
