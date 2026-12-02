# A one-hour learning guide

## 1. Counts before topics (10 minutes)

Read `CountVectorizer` settings. A note becomes word counts in a training-fitted vocabulary. Why use nonnegative counts for LDA rather than centered features? What changes after removing English stop words? Try a word seen only in your input: the fitted vocabulary must not grow during projection.

## 2. Understand unsupervised fitting (10 minutes)

Trace `setup()` into `fit(train.text.tolist())`. The authored themes exist for evaluation but never train the model. The model learns recurring word co-occurrence structure. Explain why fixing four topics from an authored four-theme corpus is a teaching choice, not automatic discovery of the correct topic count.

## 3. Read the components (10 minutes)

Inspect `lda.components_`: one row per topic, one column per vocabulary word. These positive variational parameters can be viewed as word pseudocounts. The UI ranks them to show top words. Topic 1 is not intrinsically gardening; a different fit can reorder topics. Representatives maximize training-topic weight, so they are illustrative, not an unbiased quality test.

## 4. Follow the unknown-input guard (10 minutes)

Try `compost quasar`. One analyzed token occurrence is known, one is unknown, giving 50% coverage. Try `quasar nebula galaxy` or only stop words: no topic allocation should appear. Why could a prior-only vector mislead? Why is high vocabulary coverage still not a confidence guarantee?

## 5. Evaluate honestly (10 minutes)

Compare dominant topics with authored test themes using adjusted Rand index. It compares partitions while ignoring numeric label permutations. ARI is not a percentage of correctly named categories. Test notes are new combinations of reused sentences, making the measured result easy; explain why “held out” does not automatically mean a realistic generalization test. Perplexity is another model diagnostic, not human topic quality.

## 6. Connect to engineering (10 minutes)

Run pytest. Find checks for text-only fitting inputs, disjoint full notes, immutable vocabulary/components at inference, unknown-only inputs avoiding transform, normalized weights and UI reruns. Explain why a test that only checks four numbers sum to one would miss a model that always returns its prior.

## Small next exercises

1. Write genuinely new sentences without reusing fragments, preserve them as an untouched test set, and report vocabulary gaps and failure cases.
2. Select topic count using a separate validation protocol plus human inspection. Do not repeatedly optimize on the current tiny test partition.
3. Compare LDA with NMF on TF-IDF under an explicit evaluation plan; the inputs and objectives differ.
4. Try negated and mixed notes. Describe where bag-of-words loses meaning rather than claiming the model understands the text.

## Internship explanation

“I built a local unsupervised topic explorer with train-only word counts and LDA. I separated authored labels from fitting, added an unknown-vocabulary guard, and tested inference immutability. It recovered the partitions of a small original synthetic corpus, but its test notes reuse sentence fragments, so I did not claim real-world semantic accuracy.”

Be ready to answer: What is a topic mixture? How is this different from supervised classification? What does ARI measure? Why are topic numbers arbitrary? What happens to unknown words? Why can bag-of-words fail on negation? What are the limits of synthetic held-out notes?
