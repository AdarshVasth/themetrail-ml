# ThemeTrail ML 📚

Explore recurring themes in short notes using **unsupervised Latent Dirichlet Allocation (LDA)**. The local demo learns topic-word patterns, shows representative training notes, and projects a new note into a four-topic mixture. It reports vocabulary coverage and declines to show an allocation when none of the input terms are known.

The corpus contains original fictional community notes about gardening, cycling, coding and music. Authored theme labels and note IDs are **never used for fitting**. No paid API, GPU, model download, account or external dataset is required. This is a count-based topic model, not an LLM or a text generator.

## Run locally

Verified on Linux with Python 3.12.16; Windows/macOS execution has not been tested.

```bash
git clone https://github.com/AdarshVasth/themetrail-ml.git
cd themetrail-ml
python -m venv .venv
```

Activate using `source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell, then:

```bash
python -m pip install -r requirements-tested.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the localhost URL printed by Streamlit. Inspect learned topic words and representative notes, type a short English note (up to 5,000 characters), then inspect its mixture weights and download the analysis JSON. Try `compost soil seedlings`, `guitar melody piano`, a mixed note, and the unknown-only input `quasar nebula galaxy`.

The exact verified environment is pinned in `requirements-tested.txt`; `requirements.txt` gives ranges for a fresh resolver. Initial dependency installation needs internet; training and use afterward are local. Streamlit usage telemetry is disabled. The fitted model is cached in process memory. User-entered notes are transformed locally and are not written to project files; there is no upload, account, remote inference route or model-pickle loading. Run bound to loopback as shown.

## Actual ML pipeline

1. **Training text only:** `fit()` accepts a list/tuple of strings. `setup()` passes only the 160 training notes' `text` column, excluding authored theme, note ID and split metadata.
2. **Raw word counts:** `CountVectorizer` lowercases, removes scikit-learn's English stop words, keeps default word tokens of at least two characters, requires document frequency ≥2, drops terms appearing in more than 95% of training notes, and caps the vocabulary at 800. It fits vocabulary only on training text. Counts, not TF-IDF, go into LDA.
3. **Learned topic structure:** `LatentDirichletAllocation(n_components=4, learning_method='batch', max_iter=30, random_state=7, n_jobs=1, evaluate_every=-1)` fits variational topic-word parameters. The default document-topic and topic-word priors are each 1/4. The fixed run completes 30 training passes; no convergence guarantee or topic-count search is claimed.
4. **Inspection:** top words rank each fitted component's positive word pseudocounts. Representative notes are the three training notes with largest weight for that topic, not independently chosen evidence of quality.
5. **New notes:** use the frozen vocabulary and fitted LDA transform. The four nonnegative weights sum to one. They describe this model's inferred document-topic mixture, **not calibrated probabilities of authored categories or a confidence interval**. Topic numbers are arbitrary and can permute across fits; no semantic names are assigned automatically.

This differs from supervised routing: no target category trains the model, and a document can have weight on multiple topics. It also differs from linear discriminant analysis, which shares the acronym LDA but is a different method.

## Unknown vocabulary boundary

Coverage is `known token occurrences / analyzed token occurrences`, after tokenization and stop-word removal. Repeated words count repeatedly. If preprocessing leaves no tokens, coverage is zero. Unknown words do not enter the count vector.

If zero known tokens remain, the application returns `status='no_known_terms'` and `weights=null` **without calling LDA transform**. This avoids presenting a prior-only distribution as content evidence. With some known terms, it still projects the note; coverage below 50% triggers an illustrative caution. That threshold is a UI heuristic, not a validated rejection rule. Even 100% known vocabulary does not establish correct semantics.

## Original corpus and evaluation

`corpus.py` contains 60 original sentence fragments: three groups of five per theme. The generator selects 50 distinct three-fragment combinations per theme using seed 23, assigns 40 to training and 10 to testing, then combines them into full notes. This yields **160 train / 40 test** notes, with no exact full-note duplicates or overlapping note IDs.

**Individual sentence fragments are deliberately reused across partitions.** The test therefore checks recognition of new combinations of familiar fragments, not generalization to new writing styles, unseen source material or real community notes. The four-topic count was fixed because the teaching corpus was authored around four themes; it was not inferred as an optimal number of topics. Shared grammar and strongly separated vocabulary make this an easy synthetic benchmark.

`python evaluate.py` fits an actual model and transforms held-out notes without refitting. Authored test themes are used only afterward to compare dominant-topic groupings with authored groupings using **adjusted Rand index (ARI)**. ARI is invariant to topic-number relabeling; it is not classification accuracy. A one-topic grouping is a trivial reference, not a trained competing model. All-unknown test notes are explicitly excluded and counted; if every note is unknown, metrics are undefined/null.

Measured on 2026-12-02:

| Check | Measured value |
|---|---:|
| Training notes | 160 |
| Test notes | 40 |
| Evaluated notes | 40 |
| Unknown-only test notes | 0 |
| Vocabulary size | 235 |
| Adjusted Rand index | 1.000000 |
| One-topic reference ARI | 0.000000 |
| Held-out approximate perplexity | 245.442077 |
| LDA training passes | 30 |


The ARI of 1.0 means the dominant-topic partition matched the authored theme partition on these 40 simple recombined notes. It does not mean perfect semantic understanding or guarantee results on real text. No repeated-seed study, confidence interval or significance test was performed.

Held-out perplexity is scikit-learn's approximate variational-bound diagnostic on known-vocabulary counts. It is model/vocabulary dependent, not a semantic accuracy score. Do not compare this number directly across different vocabularies or use it alone to choose meaningful topics.

## Architecture

- `corpus.py`: original fragment grammar and fixed disjoint full-note partitions.
- `topics.py`: text validation, train-only count vocabulary, LDA fitting, topic words, representative notes, projection and evaluation.
- `app.py`: cached training, inspection controls, vocabulary warning, mixture chart and JSON export.
- `evaluate.py`: benchmark and corpus/audit export; rewrites only five known files in `data/`.
- `data/`: complete original train/test notes, learned words, held-out allocations and metrics, with provenance notes.
- `tests/`: text/partition boundaries, actual fitted components and data-dependent projections, no-refit checks, unknown-only guard, ARI label invariance and Streamlit interactions.
- `docs/LEARNING.md`: student learning path and internship discussion.
- `docs/VALIDATION.md`: verification scope and limitations.

## Reproduce checks

```bash
python evaluate.py
python -m pytest -q
python -m pip check
```

Recorded checks used `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to limit numerical-library threading overhead. Floating-point output and fitted component ordering may vary across platforms or dependency versions. The app and tests regenerate the fixed corpus rather than using evaluation CSV columns as fitting inputs.

## Limitations

This is a small English bag-of-words model. It ignores word order and cannot handle negation, sarcasm, context, spelling variation, synonyms or multilingual input reliably. Short or mixed-topic notes can be ambiguous. Fixed stop words can remove useful words; there is no stemming, lemmatization, embedding or semantic language model. LDA can split one theme or merge several, and different topic counts/seeds may give different structures. Mixture weights are not calibrated category scores. Representatives are training examples, not evidence of generalization. No real-corpus, cross-platform, public deployment, model safety or production privacy validation is claimed.

## Sources and rights

Current APIs checked on 2026-12-02 against official [LatentDirichletAllocation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.LatentDirichletAllocation.html), [CountVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html), [adjusted Rand index](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html) and [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest) documentation. Actual execution used the versions recorded in `requirements-tested.txt`.

All project code and sentence fragments are original and MIT licensed. No personal files, credentials, real messages, copyrighted news corpus or third-party datasets are included.
