# ICD-9 Chapter Mapping Pipeline

Maps ICD-9 diagnosis titles to disease chapters with embedding retrieval and optional human-in-the-loop review.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

This repository implements ICD-9 chapter mapping (`icd9-mapper`). Input is a diagnosis title such as `Chills (without fever)`. Output is the top-3 ICD-9 chapters with cosine-similarity scores.

---

## Pipeline

```mermaid
flowchart TD
    A["D_ICD_DIAGNOSES.csv<br/>ICD-9 dictionary titles"] --> B["Map icd9_code to chapter<br/>numeric ranges, V codes, E codes"]
    B --> C["Drop Unknown chapter labels"]
    C --> D["spaCy tokenize long_title<br/>keep clinical negations"]
    D --> E["Stratified 80/20 split<br/>random_state=42"]
    E --> F["Held-out titles<br/>n=2914"]
    G["18 chapter prototype texts"] --> H["Embed with MiniLM<br/>and/or Bio_ClinicalBERT"]
    F --> I["Embed held-out titles"]
    H --> J["Cosine similarity retrieval<br/>top-3 chapters"]
    I --> J
    J --> K["Evaluate top-1, top-3, macro F1<br/>save JSON and confusion matrix"]
    J --> L["Optional HITL CLI review<br/>accept, override, skip, or quit"]
    L --> M["results/human_review_log.csv"]
    K --> N["results/*_eval.json<br/>results/*_confusion.png"]
```

The retrieval index is built from 18 chapter prototype strings in `src/embedder.py`. Held-out evaluation uses dictionary `long_title` text after spaCy normalization. The 80% split is created in `main.py` and is unused when the chapter index is built.

---

## Data

Both CSV files in `data/raw/` are byte-identical to the corresponding tables in [MIMIC-III Clinical Database Demo v1.4](https://doi.org/10.13026/C2HM2Q) on PhysioNet. SHA-256 checksums match the published `SHA256SUMS.txt`.

| File | Rows | Role in this repo |
|------|------|-------------------|
| `data/raw/D_ICD_DIAGNOSES.csv` | 14,567 | ICD-9 dictionary used by `main.py`. Columns: `row_id`, `icd9_code`, `short_title`, `long_title`. |
| `data/raw/DIAGNOSES_ICD.csv` | 1,761 | Demo diagnosis assignments for 100 `subject_id` values and 129 `hadm_id` values. Included with the dictionary; unused by the current pipeline. |

Chapter labels are assigned in `src/preprocess.py` from ICD-9 numeric ranges plus V-code and E-code prefixes. On this dictionary, every row received a chapter label (0 `Unknown`). The labeled set contains 19 chapters:

| Chapter | Count |
|---------|------:|
| Injury and Poisoning | 2,587 |
| Nervous System and Sense Organs | 1,399 |
| Supplementary E Codes | 1,291 |
| Infectious and Parasitic Diseases | 1,270 |
| Supplementary V Codes | 1,109 |
| Pregnancy, Childbirth, Puerperium | 1,104 |
| Neoplasms | 988 |
| Musculoskeletal and Connective Tissue | 892 |
| Digestive System | 596 |
| Mental Disorders | 477 |
| Circulatory System | 474 |
| Congenital Anomalies | 421 |
| Genitourinary System | 389 |
| Symptoms, Signs, Ill-defined Conditions | 372 |
| Endocrine, Nutritional, Metabolic, Immunity | 335 |
| Perinatal Conditions | 281 |
| Respiratory System | 255 |
| Skin and Subcutaneous Tissue | 204 |
| Diseases of the Blood | 123 |

The MIMIC-III demo excludes free-text notes. Evaluation in this repository is therefore a dictionary-title retrieval task.

---

## Results

Metrics below are copied from the committed evaluation files in `results/`. Both runs used 2,914 held-out titles.

| Model | Top-1 accuracy | Top-3 accuracy | Macro F1 | n |
|-------|----------------|----------------|----------|--:|
| MiniLM (`all-MiniLM-L6-v2`) | 0.4423 | 0.6935 | 0.4119 | 2,914 |
| ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`) | 0.4348 | 0.6496 | 0.3926 | 2,914 |

Sources: `results/minilm_eval.json`, `results/clinicalbert_eval.json`.

![MiniLM confusion matrix](results/minilm_confusion.png)

![ClinicalBERT confusion matrix](results/clinicalbert_confusion.png)

### Logged review examples

`results/human_review_log.csv` contains 27 reviewed titles from a session on 2026-02-25. In that log, the model's top-1 chapter matched the gold label on 18/27 rows, and the recorded human chapter matched the gold label on 26/27 rows. Scores below are rounded to 3 decimal places, matching the CLI display.

| Title | Gold chapter | Model top-1 | Score | Human choice |
|-------|--------------|-------------|------:|--------------|
| Chills (without fever) | Symptoms, Signs, Ill-defined Conditions | Symptoms, Signs, Ill-defined Conditions | 0.515 | rank 1 |
| Malignant neoplasm of parietal lobe | Neoplasms | Neoplasms | 0.454 | rank 1 |
| Bagassosis | Respiratory System | Congenital Anomalies | 0.260 | rank 3 (Respiratory System) |
| Sickle-cell trait | Diseases of the Blood | Symptoms, Signs, Ill-defined Conditions | 0.291 | rank 2 (Diseases of the Blood) |
| Personal history of malignant neoplasm of eye | Supplementary V Codes | Neoplasms | 0.483 | rank 2 (Supplementary V Codes) |
| Endocrine disorder arising from mental factors | Mental Disorders | Endocrine, Nutritional, Metabolic, Immunity | 0.491 | rank 1 |

### Scope notes from the code

- `CHAPTER_DESCRIPTIONS` in `src/embedder.py` indexes 18 chapters. Gold labels include a 19th chapter, `Supplementary E Codes`, which has no prototype in that index. A MiniLM re-run of `python main.py --model minilm` reproduced the committed JSON metrics and reported Supplementary E Codes F1 = 0.00 on 258 held-out titles.
- `main.py` evaluates chapter retrieval on dictionary titles and writes outputs under `results/`.
- The committed review log is a 27-row sample. It is an audit trail for the CLI, separate from the 2,914-title held-out metrics.

---

## Design choices

**Clinical negations.** `src/preprocess.py` keeps tokens such as `no`, `denies`, and `without`. The normalizer skips punctuation and whitespace and otherwise keeps lowercased tokens.

**Chapter index.** Retrieval is scored against 18 chapter prototype texts. Using the dictionary titles themselves as the index would make each title retrieve its own description.

**Two embedding models.** MiniLM is the general sentence-transformers baseline. Bio_ClinicalBERT uses mean pooling over `emilyalsentzer/Bio_ClinicalBERT` hidden states, then L2 normalization.

---

## Quick Start

```bash
git clone https://github.com/TLDDODO/icd9-mapper.git
cd icd9-mapper

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Confirm that the dictionary and demo diagnosis files are present:

```
data/raw/
├── D_ICD_DIAGNOSES.csv
└── DIAGNOSES_ICD.csv
```

```bash
# Full run: MiniLM and ClinicalBERT
python main.py

# MiniLM only
python main.py --model minilm

# ClinicalBERT only
python main.py --model clinicalbert

# Evaluation, then an interactive review session
python main.py --model minilm --review
```

`--review` uses MiniLM predictions when MiniLM is run; otherwise it uses ClinicalBERT. The CLI accepts `1` / `2` / `3` to select a predicted chapter, `s` to skip, and `q` to quit. Each completed decision is appended to `results/human_review_log.csv`.

The first run downloads `all-MiniLM-L6-v2` and, when ClinicalBERT is selected, `emilyalsentzer/Bio_ClinicalBERT`.

---

## Repository layout

| Path | Description |
|------|-------------|
| `main.py` | CLI entry point: load dictionary, preprocess, split, retrieve, evaluate, optional review |
| `src/preprocess.py` | Text cleaning, spaCy normalization, ICD-9 chapter labels |
| `src/embedder.py` | MiniLM and Bio_ClinicalBERT encoders; 18-chapter prototype index |
| `src/retriever.py` | Cosine-similarity top-k retrieval |
| `src/evaluator.py` | Top-1 / top-3 accuracy, macro F1, classification report, confusion matrix |
| `src/human_review.py` | CLI review session and CSV audit log |
| `data/raw/D_ICD_DIAGNOSES.csv` | MIMIC-III demo ICD-9 diagnosis dictionary |
| `data/raw/DIAGNOSES_ICD.csv` | MIMIC-III demo diagnosis assignments |
| `results/minilm_eval.json` | Saved MiniLM metrics |
| `results/clinicalbert_eval.json` | Saved ClinicalBERT metrics |
| `results/minilm_confusion.png` | MiniLM confusion matrix |
| `results/clinicalbert_confusion.png` | ClinicalBERT confusion matrix |
| `results/human_review_log.csv` | Logged HITL decisions |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Python, virtualenv, and OS junk ignore rules |
| `LICENSE` | MIT License |

---

## Reproducibility

- Split: `train_test_split(..., test_size=0.2, random_state=42, stratify=chapter)` → 11,653 train / 2,914 test titles.
- Evaluation text: spaCy-normalized `long_title` (`norm_text`).
- Retrieval: L2-normalized embeddings; cosine similarity equals the dot product.
- ClinicalBERT encoding: mean pooling, `max_length=128`, batch size 32.
- ClinicalBERT loading converts the published `pytorch_model.bin` checkpoint to `model.safetensors` in the local Hugging Face cache, then loads that file. This keeps the original Bio_ClinicalBERT weights usable on current PyTorch.
- MiniLM encoding: `sentence-transformers` with `normalize_embeddings=True`.
- Metrics in `results/*_eval.json` are rounded to 4 decimal places by `src/evaluator.py`.
- Re-running `python main.py` regenerates the JSON files and confusion-matrix PNGs in `results/`.
- A MiniLM re-run during repository hygiene checks reproduced `top1_accuracy=0.4423`, `top3_accuracy=0.6935`, `macro_f1=0.4119`, and `n_samples=2914`.
- A ClinicalBERT re-run on current library versions completed with `top1_accuracy=0.4345`, `top3_accuracy=0.6517`, `macro_f1=0.3911`, and `n_samples=2914`. The committed `results/clinicalbert_eval.json` remains the reported ClinicalBERT result.

Data citation: Johnson, A., Pollard, T., & Mark, R. (2019). MIMIC-III Clinical Database Demo (version 1.4). PhysioNet. https://doi.org/10.13026/C2HM2Q

---

## License

Code in this repository is released under the [MIT License](LICENSE). The MIMIC-III demo tables remain subject to the PhysioNet MIMIC-III demo terms.
