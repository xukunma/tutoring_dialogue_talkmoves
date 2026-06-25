# Final Report

## Summary

This project evaluates tutor talk-move prediction on QATD-2k, a dataset of real
math tutoring dialogues. The target is `TalkMovePrediction` for tutor messages.
The split is grouped by `InterventionId` to reduce dialogue-level leakage.

The strongest model is a sparse lexical and local context baseline:

```text
TF-IDF current tutor message + previous message + numeric structural features
LinearSVC(C=0.1, class_weight="balanced")
```

Frozen SentenceTransformer embeddings did not improve performance. This is a
useful negative result: the task appears to depend more on local phrasing and
label-boundary clarity than on general semantic representation.

## Experimental Setup

Task:

```text
Input: tutor message, previous message context, optional structural features
Target: TalkMovePrediction
Split: grouped by InterventionId
Primary metric: macro F1
```

Primary baseline:

```text
Current tutor message TF-IDF
Previous message TF-IDF
Numeric structural features
LinearSVC(C=0.1, class_weight="balanced")
```

Embedding baseline:

```text
SentenceTransformer(all-MiniLM-L6-v2)
Input text: previous message + current tutor message
Classifiers: LogisticRegression and LinearSVC
Tuning: C selected on dev macro F1
```

## Results

| Model | Representation | Dev macro F1 | Test sanity macro F1 |
| --- | --- | ---: | ---: |
| LinearSVC(C=0.1) | TF-IDF current + previous + numeric | 0.654 | 0.634 |
| LinearSVC(C=0.03) | SentenceTransformer previous + tutor | 0.499 | 0.487 |
| LogisticRegression(C=0.3) | SentenceTransformer previous + tutor | 0.466 | not selected |

The embedding result is substantially below the sparse baseline. LinearSVC is
also stronger than LogisticRegression under the same embeddings, but classifier
choice does not close the gap.

## Error Pattern

The largest remaining confusion is the boundary between `<None>` and
`<Revoicing>`. A manual hard-case audit found:

| Audit category | Count | Share |
| --- | ---: | ---: |
| label_ambiguous | 29 | 67.4% |
| possible_label_noise | 3 | 7.0% |
| model_error | 5 | 11.6% |
| rare_label_unstable | 6 | 14.0% |

This suggests that the next bottleneck is label definition, not model capacity.

## Conclusion

The project stops at a reproducible baseline plus label-boundary audit. The
main claim is:

> For QATD-2k tutor talk-move prediction, a tuned TF-IDF context baseline
> outperforms frozen sentence embeddings, and remaining errors are dominated by
> label-boundary ambiguity.

Future work should prioritize annotation guidelines, label consolidation,
abstention, or adjudication before adding larger models.

