# Model Card

## Model

Selected baseline:

```text
TF-IDF current tutor message + previous message + numeric structural features
LinearSVC(C=0.1, class_weight="balanced")
```

## Task

Predict tutor talk-move labels from tutor messages in question-anchored math
tutoring dialogues.

## Dataset

Source: Eedi Question-Anchored-Tutoring-Dialogues-2k.

Raw dataset files are not committed. Scripts load the dataset from Hugging Face.

## Intended Use

This model is intended for research and exploratory learning analytics:

- studying tutor discourse patterns
- building leakage-aware text classification baselines
- identifying hard cases for annotation review
- comparing sparse lexical features against frozen embeddings

## Out-of-Scope Use

Do not use this model for:

- student surveillance
- teacher evaluation
- automated grading
- high-stakes educational decisions
- re-identification or profiling

## Split Design

The split is grouped by `InterventionId`, not by random message rows. This
reduces dialogue-level leakage because messages in the same intervention share
context.

## Metrics

Primary metric: macro F1.

Reason: the label distribution is imbalanced, and minority talk moves matter.
Accuracy alone would overstate model quality.

Current result:

```text
Dev macro F1: 0.654
Group CV macro F1: 0.638 +/- 0.017
Test sanity-check macro F1: 0.634
```

The test score is treated as a sanity check because test performance was viewed
during iterative exploration.

## Limitations

- `<Restating>` has very low support.
- `<None>` and `<Revoicing>` are semantically ambiguous.
- A manual audit of 43 hard dev-set cases found 67.4% `label_ambiguous` and
  7.0% `possible_label_noise`, while only 11.6% were clear `model_error`.
- Frozen sentence embeddings underperformed the TF-IDF context baseline.
- This model should not be deployed for high-stakes decisions.

## Recommendation

Do not scale to larger models before improving annotation clarity. The next
research step should be label-boundary adjudication, label consolidation, or an
abstention-aware evaluation design.

