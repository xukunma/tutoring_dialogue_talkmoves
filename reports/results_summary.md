# Results Summary

This page summarizes aggregate experiment results only. It does not include raw dialogue text.

## Headline Result

**Best reproducible baseline:** TF-IDF current tutor message + previous message + numeric structural features, trained with `LinearSVC(C=0.1, class_weight="balanced")`.

| Split | Accuracy | Macro F1 | Weighted F1 |
| --- | --- | --- | --- |
| Dev | 0.854 | 0.654 | 0.858 |
| Test sanity | 0.853 | 0.634 | 0.858 |

The test split is reported as a sanity check, not as a model-selection target.

## Per-Class Performance

The weakest labels are shown first. Low-support labels should be interpreted cautiously.

| Label | Dev F1 | Dev n | Test F1 | Test n |
| --- | --- | --- | --- | --- |
| `<Restating>` | 0.250 | 10 | 0.000 | 3 |
| `<Getting Student to Relate>` | 0.412 | 39 | 0.588 | 32 |
| `<Revoicing>` | 0.547 | 531 | 0.531 | 538 |
| `<Keep Together>` | 0.762 | 943 | 0.791 | 933 |
| `<Press for Reasoning>` | 0.819 | 40 | 0.747 | 49 |
| `<Press for Accuracy>` | 0.879 | 1811 | 0.880 | 1759 |
| `<None>` | 0.907 | 4912 | 0.902 | 4884 |

## Top Development-Set Confusions

These aggregate counts point to the main label-boundary problems.

| True label | Predicted label | Count |
| --- | --- | --- |
| `<None>` | `<Revoicing>` | 332 |
| `<Revoicing>` | `<None>` | 185 |
| `<None>` | `<Keep Together>` | 173 |
| `<Keep Together>` | `<Press for Accuracy>` | 169 |
| `<Press for Accuracy>` | `<None>` | 92 |
| `<Press for Accuracy>` | `<Keep Together>` | 62 |
| `<None>` | `<Press for Accuracy>` | 58 |
| `<Press for Accuracy>` | `<Revoicing>` | 35 |
