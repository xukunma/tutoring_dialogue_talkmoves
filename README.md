# Tutor Talk-Move Classification on QATD-2k

This repository studies tutor talk-move prediction in real math tutoring
dialogues from the Eedi Question-Anchored-Tutoring-Dialogues-2k dataset.

The main finding is negative but informative: a tuned sparse lexical and local
context baseline outperforms frozen sentence embeddings. The remaining errors
appear to be driven more by label-boundary ambiguity than by model capacity.

## Results

| Model | Features | Dev macro F1 | Test sanity macro F1 |
| --- | --- | ---: | ---: |
| LinearSVC | TF-IDF current tutor message + previous message + numeric context | 0.654 | 0.634 |
| LinearSVC | SentenceTransformer previous + tutor embedding | 0.499 | 0.487 |
| LogisticRegression | SentenceTransformer previous + tutor embedding | 0.466 | not selected |

The test score is reported as a sanity check, not a model-selection target.

## Interpretation

The frozen embedding models underperform the TF-IDF context baseline. This
suggests that this task depends heavily on local wording and discourse cues
such as short prompts, follow-up patterns, and tutor phrasing. These cues are
preserved by TF-IDF features but can be compressed away by general-purpose
sentence embeddings.

A manual audit of 43 hard development-set cases found:

| Audit category | Count | Share |
| --- | ---: | ---: |
| label_ambiguous | 29 | 67.4% |
| possible_label_noise | 3 | 7.0% |
| model_error | 5 | 11.6% |
| rare_label_unstable | 6 | 14.0% |

The project therefore stops at baseline and audit evidence rather than adding
larger models. The practical next step would be clearer annotation guidelines,
not transformer fine-tuning.

## Reproduction

Create an environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Run the main TF-IDF baseline:

```bash
python scripts/run_tfidf_baseline.py
```

Run the optional embedding baseline:

```bash
python -m pip install -r requirements-embeddings.txt
python scripts/run_embedding_baseline.py
```

Generate a Markdown results summary after running scripts:

```bash
python scripts/write_report_tables.py
```

Scripts write aggregate metrics to `outputs/`. They do not save raw dialogue
text.

## Repository Structure

```text
src/talkmoves/
  data.py          # dataset loading, tutor-message frame, grouped split
  features.py      # TF-IDF and embedding model builders
  evaluation.py    # metrics, per-class tables, aggregate confusions

scripts/
  run_tfidf_baseline.py
  run_embedding_baseline.py
  write_report_tables.py

reports/
  final_report.md
  model_card.md
  codebook_v0_1.md
```

## Dataset

Dataset: Eedi Question-Anchored-Tutoring-Dialogues-2k

Source: https://huggingface.co/datasets/Eedi/Question-Anchored-Tutoring-Dialogues-2k

Raw dataset files are not included in this repository. The scripts load the
dataset from Hugging Face.

## Responsible Use

This project is for research and exploratory learning analytics. It should not
be used for student surveillance, teacher evaluation, automated grading,
high-stakes educational decisions, re-identification, or profiling.

