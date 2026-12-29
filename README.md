# icd9-mapper

A research prototype that suggests ICD-9-CM codes for short free-text admission diagnoses, quotes the words behind each code, and checks the result against basic sequencing rules.

On 95 admission diagnoses, the first code was right for 71 (74.7%) with the LLM layer and 39 (41.1%) with embeddings alone. "Right" means that the code was accepted in review (labeled first by an LLM, then checked by the author) and ICD-9-CM allows it in first position. **No certified coder has checked these results.**

## What this is not

- **Not a tool for current coding work.** ICD-9-CM was retired in the US on 1 October 2015. The ICD-10-CM codes shown are a crosswalk of the ICD-9 answer, and ICD-10-CM is the US version, not the ICD-10-AM used in Singapore's hospital statistics.
- **Not chart coding.** The inputs are admission labels of a few words, such as `SEPSIS` or `CHEST PAIN/ CATH`. Coders work from the whole record: these 129 admissions carry 1,761 discharge codes, about 14 each. MIMIC-III demo has no clinical notes, so this project cannot test that task.
- **Not autonomous.** A person must confirm every suggestion, whether it is labeled **high confidence** or **needs review**.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)

## Example

Actual output of the optional Step 2 LLM layer for `SEPSIS;PNEUMONIA;TELEMETRY`, formatted as the CLI prints it from the saved run in [`results/llm_admissions_95_run.json`](results/llm_admissions_95_run.json), with the sequencing check applied. The non-diagnosis term `TELEMETRY` was stripped, so the rewritten diagnoses are only sepsis and pneumonia. The selected codes are `99591` Sepsis and `486` Pneumonia, organism unspecified, with the verbatim quotes `"SEPSIS"` and `"PNEUMONIA"`. The ICD-10-CM lines are the official CMS 2018 GEMs crosswalk for those ICD-9 codes.

Both titles match the text, but the answer is still wrong as a code list: ICD-9-CM requires the systemic infection code before `99591`. The check catches this and sends the case to a person.

The saved run requested `deepseek-chat`. The API reported the model name as `deepseek-flash`, which is the name printed below. A later live call can change the rationale wording.

```console
$ python main.py --predict "SEPSIS;PNEUMONIA;TELEMETRY" --use-llm
Input: SEPSIS;PNEUMONIA;TELEMETRY
Model: minilm (code index) + LLM (deepseek-flash)
Rewritten diagnoses: ["sepsis", "pneumonia"]
1. 99591 | Sepsis | Injury and Poisoning
   quote: "SEPSIS"
   rationale: Sepsis is explicitly stated as the first admission diagnosis.
   ICD-10-CM: A41.9 Sepsis, unspecified organism [approximate=true]
2. 486 | Pneumonia, organism unspecified | Respiratory System
   quote: "PNEUMONIA"
   rationale: Pneumonia is stated without organism specification, matching unspecified pneumonia.
   ICD-10-CM: J18.9 Pneumonia, unspecified organism [approximate=true]
verified: True
ICD-10-CM codes and names come from the official CMS 2018 GEMs crosswalk, not direct model predictions.
coding issue: 99591 cannot be listed first; the underlying condition goes before it.
coding issue: No systemic infection code is listed before 99591. If the organism is not documented, that is usually 0389.
routing: needs review
Human confirmation is required for both high confidence and needs review predictions.
```

## Quick Start

```bash
git clone https://github.com/TLDDODO/icd9-mapper.git
cd icd9-mapper

python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Single prediction (MiniLM by default)
python main.py --predict "SEPSIS"
python main.py --predict "SEPSIS" --model clinicalbert --threshold 0.95
python main.py --predict "SEPSIS" --json

# Optional Step 2 LLM layer (off by default)
python main.py --predict "SEPSIS;PNEUMONIA;TELEMETRY" --use-llm

# Admission diagnoses: code-level index and chapter-prototype comparison
python main.py --source admissions
python main.py --source admissions --model both --run-name my_run

# Dictionary evaluation: MiniLM and ClinicalBERT
python main.py
python main.py --model minilm
python main.py --model clinicalbert

# Dictionary evaluation, then an interactive review session
python main.py --model minilm --review

# Tests
python -m pytest -q
```

The first run downloads `all-MiniLM-L6-v2` and, when ClinicalBERT is selected, `emilyalsentzer/Bio_ClinicalBERT`.

## How predictions are made

- **Preprocessing.** General clinical abbreviations in `src/clinical_abbreviations.py` are expanded, and the text is split into individual diagnoses on semicolons, slashes, backslashes, commas, and other separators. Non-diagnosis workflow terms listed in `src/non_diagnosis_terms.py`, such as `CATH`, `SDA`, `TELEMETRY`, and `PRE HYDRATION`, are removed before retrieval. If no diagnosis remains, the output is `no diagnosis found`.
- **Code index.** The default MiniLM index contains all 14,567 `long_title` entries from `D_ICD_DIAGNOSES.csv` and is cached in `data/cache/`. ClinicalBERT can also be used. Each sub-diagnosis is retrieved separately, and up to five ICD-9 codes are returned, with chapters derived from the codes.
- **Merging.** When a text contains several diagnoses, candidates are taken from each diagnosis in turn and deduplicated. Personal history and family history V codes are moved behind other candidates unless the input mentions history.
- **Routing.** A prediction is labeled `high confidence` when the score of its first candidate is at least 0.92 and that code is allowed in first position, and `needs review` otherwise. Change the threshold with `--threshold`. A human reviewer confirms both tiers.

### Sequencing check

`src/coding_rules.py` applies four ICD-9-CM rules to the ordered codes. Any hit is printed as a `coding issue` and forces `needs review`. It never changes the codes.

- Sepsis and SIRS codes (`995.9x`) and septic shock (`785.52`) are not listed first.
- `995.91` and `995.92` need a systemic infection code, such as `038.9`, before them.
- External-cause E codes are not listed first.
- Manifestation codes ("in diseases classified elsewhere") are not listed first.

This is a small part of the [official guidelines](https://stacks.cdc.gov/view/cdc/140851). No issue reported does not mean the coding is correct.

### Optional LLM layer

The Step 2 LLM layer is off by default. Enable it for a single prediction with `--use-llm`. It rewrites the admission text, retrieves up to 20 ICD-9 candidates from the code index, asks the model to select codes only from that list, then checks the selection automatically.

- `--llm-base-url` sets an OpenAI-compatible API base URL. The default is `https://api.deepseek.com/v1`. A local Ollama server can be used with a URL such as `http://localhost:11434/v1`.
- `--llm-model` sets the model name. The default is `deepseek-chat`.
- `--llm-api-key-env` names the environment variable that holds the API key. The default is `DEEPSEEK_API_KEY`.

Using an external API sends the input text to that service. API keys are read only from environment variables and must never be committed. A local URL (`localhost` or `127.0.0.1`) may omit the key.

Automatic verification requires every selected code to be one of the retrieved candidates, with no duplicates, and requires each quote to appear verbatim in the raw input. A prediction is labeled `high confidence` only when verification passes, the sequencing check finds nothing, at least one code is selected, and the first selected code matches the vector retrieval top-1 code. Otherwise it is labeled `needs review`. A human reviewer still confirms both tiers.

| | Embeddings only | With the LLM |
|---|---|---|
| Accepted in review | 43/95 (45.3%) | 76/95 (80.0%) |
| **Accepted and allowed in first position** | **39/95 (41.1%)** | **71/95 (74.7%)** |
| High confidence without the sequencing check: correct | 18/24 (75.0%) | 37/45 (82.2%) |
| High confidence with the sequencing check: correct | 18/20 (90.0%) | 37/41 (90.2%) |

"Correct" in the last two rows uses the stricter definition in bold.

Limits of these numbers:

- An LLM made the first-pass labels and the author, who is not a certified coder, checked them. The files hold only the final labels, so they do not show which ones the author changed. `reviewed_at` is one batch timestamp per file, not the time of each judgement.
- The review accepted `99591` as a first code for all four sepsis texts, which ICD-9-CM does not allow, so other labels may contain errors too.
- The review covered only the candidates offered. It did not record when a better code was missing.
- The saved run was made before the sequencing check existed, so the `routing` field in the saved files is the old one. The table is recomputed from those files without new LLM calls.
- With 95 short texts from one hospital, small differences mean little.

```bash
# Recompute the table: writes results/coding_rules_95.json
python scripts/apply_coding_rules.py
```

```bash
# Rebuild the blind review page from the saved run
python scripts/generate_blind_review.py
```

### ICD-10-CM crosswalk

ICD-10-CM codes and names come from the official **CMS 2018 GEMs** crosswalk (`2018_I9gem.txt`) and the CMS 2018 ICD-10-CM code descriptions (`icd10cm_codes_2018.txt`). They are not direct model predictions. All accuracy metrics are computed only on ICD-9 labels. When one ICD-9 code maps to several ICD-10-CM codes, all are listed; the original approximate flag is preserved, and codes without a mapping are shown as `no map`.

## Evaluation on admission text

The 129 admission records contain 95 unique diagnosis texts. The default MiniLM code index was evaluated on these 95 texts. The reviewer saw the original text and five shuffled candidates, without scores, model rankings, or discharge codes, and selected every candidate that matched the text. Top-1 acceptance means the first candidate was selected. Top-5 acceptance means at least one of the five candidates was selected.

| Metric | Result |
|---|---:|
| Top-5 acceptance | 70/95 (73.7%) |
| Top-1 acceptance | 43/95 (45.3%) |
| High confidence (first-candidate score >= 0.92; 24/95 texts): Top-1 acceptance | 22/24 (91.7%) |
| Needs review (first-candidate score < 0.92; 71/95 texts): Top-1 acceptance | 21/71 (29.6%) |

Suggestions were labeled first by an LLM against a fixed rubric, then checked by the author. This table shows acceptance only, before the sequencing check; see the stricter figures under [Optional LLM layer](#optional-llm-layer).

The 0.92 threshold was chosen on the same 95-item dataset. These numbers were measured **before** adding the non-diagnosis procedural term filter (`CATH`, `SDA`, `TELEMETRY`, `PRE HYDRATION`, etc.). After filtering, candidates changed for 17 of the 95 texts; those changed candidates were not re-evaluated by the reviewer.

Sources: [`results/llm_review_annotations.csv`](results/llm_review_annotations.csv), [`results/llm_review_f_metrics.json`](results/llm_review_f_metrics.json), and `results/minilm_admissions_after_ab_predictions.json`.

```bash
# Recompute the review metrics
python scripts/score_human_review.py \
  --annotations results/llm_review_annotations.csv \
  --predictions results/minilm_admissions_after_ab_predictions.json \
  --require-complete

# Open a local blind review page (saves progress; export to CSV)
python scripts/review_app.py
```

---

## Discharge-code benchmark and dictionary evaluation

### Discharge-code benchmark

`ADMISSIONS.csv` is joined to `DIAGNOSES_ICD.csv` on `hadm_id`. The input is the free-text admission `diagnosis`, and the primary label is the discharge code with `seq_num=1`. Of 129 admissions, 0 lacked diagnosis text and 0 lacked a primary label, so all 129 were evaluated.

Code matches use the first three characters (for E codes, E plus three digits). Chapter Top-3 for the code index uses the first three unique chapters among the five predicted codes. "Before A/B" merged candidates by maximum similarity. "After A/B" introduced round-robin merging across diagnoses and demotion of history codes. The following results are from before the non-diagnosis filter; the chapter-prototype baseline was identical in the before and after A/B runs.

| Model | Index | Chapter Top-1 | Chapter Top-3 | Primary code prefix Top-5 | Any admission code prefix Top-5 |
|---|---|---:|---:|---:|---:|
| MiniLM | Code index, before A/B | 36.43% (47/129) | 53.49% (69/129) | 25.58% (33/129) | 60.47% (78/129) |
| MiniLM | Code index, after A/B | 37.98% (49/129) | 54.26% (70/129) | 25.58% (33/129) | 58.91% (76/129) |
| MiniLM | Original 18 chapter prototypes | 47.29% (61/129) | 68.22% (88/129) | N/A | N/A |
| ClinicalBERT | Code index, before A/B | 32.56% (42/129) | 51.94% (67/129) | 17.83% (23/129) | 48.06% (62/129) |
| ClinicalBERT | Code index, after A/B | 32.56% (42/129) | 48.84% (63/129) | 15.50% (20/129) | 45.74% (59/129) |
| ClinicalBERT | Original 18 chapter prototypes | 45.74% (59/129) | 69.77% (90/129) | N/A | N/A |
| — | Fixed guess: five most frequent categories across all admission codes (427, 276, 401, 584, 250) | N/A | N/A | 2.33% (3/129) | 91.47% (118/129) |
| — | Fixed guess: five most frequent primary-diagnosis categories (038, 410, 428, 518, 486) | N/A | N/A | 40.31% (52/129) | 72.87% (94/129) |

The two fixed-guess baselines use different sets of codes, with frequencies counted on the same 129 admissions ([`results/majority_baseline.json`](results/majority_baseline.json)). The five most frequent categories across all admission codes match at least one code in 118/129 admissions. The five most frequent primary-diagnosis categories match the primary code in 52/129 admissions.

Free-text admission diagnoses and final discharge ICD codes describe different things. Admission text records the initial reason for admission, whereas discharge codes are assigned after the hospital stay and include the final primary diagnosis, complications, and comorbidities. Matching admission text to its meaning is therefore a different task from predicting discharge codes, and agreement with discharge codes should not be read as a direct measure of whether a suggestion matches the admission text.

Results after adding the non-diagnosis filter:

| Model | Index | Chapter Top-1 | Chapter Top-3 | Primary code prefix Top-5 | Any admission code prefix Top-5 |
|---|---|---:|---:|---:|---:|
| MiniLM | Code index, after non-diagnosis filter | 37.98% (49/129) | 53.49% (69/129) | 25.58% (33/129) | 59.69% (77/129) |
| MiniLM | Original 18 chapter prototypes, after filter | 47.29% (61/129) | 68.22% (88/129) | N/A | N/A |
| ClinicalBERT | Code index, after non-diagnosis filter | 32.56% (42/129) | 51.94% (67/129) | 16.28% (21/129) | 46.51% (60/129) |
| ClinicalBERT | Original 18 chapter prototypes, after filter | 47.29% (61/129) | 71.32% (92/129) | N/A | N/A |

Sources: `results/*_admissions_{before_ab,after_ab,after_nondiag}_eval.json`. Running `python main.py --source admissions` writes `results/*_admissions_<run-name>_eval.json` and the corresponding predictions; the default run name is `after_nondiag`. Use a new `--run-name` to keep existing results. The names `before_ab` and `after_ab` are reserved.

### Dictionary evaluation

The original dictionary evaluation maps held-out ICD-9 titles to disease chapters using chapter prototypes only. It now includes a prototype for **Supplementary E Codes**, for 19 chapter prototypes in total. Dictionary titles are not used as the index here, because each title would retrieve itself.

```mermaid
flowchart TD
    A["D_ICD_DIAGNOSES.csv<br/>ICD-9 dictionary titles"] --> B["Map icd9_code to chapter<br/>numeric ranges, V codes, E codes"]
    B --> C["Drop Unknown chapter labels"]
    C --> D["spaCy tokenize long_title<br/>keep clinical negations"]
    D --> E["Stratified 80/20 split<br/>random_state=42"]
    E --> F["Held-out titles<br/>n=2914"]
    G["19 chapter prototype texts"] --> H["Embed with MiniLM<br/>and/or Bio_ClinicalBERT"]
    F --> I["Embed held-out titles"]
    H --> J["Cosine similarity retrieval<br/>top-3 chapters"]
    I --> J
    J --> K["Evaluate top-1, top-3, macro F1<br/>save JSON and confusion matrix"]
    J --> L["Optional CLI review<br/>accept, override, skip, or quit"]
    L --> M["results/human_review_log.csv"]
```

Held-out evaluation uses dictionary `long_title` text after spaCy normalization. The 80% split is created in `main.py` and is unused when the chapter index is built.

| Model | Chapter prototypes | Top-1 accuracy | Top-3 accuracy | Macro F1 | n |
|---|---|---:|---:|---:|---:|
| MiniLM (`all-MiniLM-L6-v2`) | Original 18 | 0.4423 | 0.6935 | 0.4119 | 2,914 |
| MiniLM (`all-MiniLM-L6-v2`) | 19, including Supplementary E Codes | 0.4815 | 0.7687 | 0.4462 | 2,914 |
| ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`) | Original 18 | 0.4348 | 0.6496 | 0.3926 | 2,914 |
| ClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`) | 19, including Supplementary E Codes | 0.4695 | 0.7248 | 0.4250 | 2,914 |

Sources: `results/minilm_eval.json`, `results/clinicalbert_eval.json`, and `results/*_dictionary_{before_e,after_e}_eval.json`.

![MiniLM confusion matrix](results/minilm_confusion.png)

![ClinicalBERT confusion matrix](results/clinicalbert_confusion.png)

---

### Earlier dictionary review log

`results/human_review_log.csv` contains 27 reviewed titles from a session on 2026-02-25. In that log, the model's top-1 chapter matched the gold label on 18/27 rows, and the recorded human chapter matched the gold label on 26/27 rows. Scores below are rounded to 3 decimal places, matching the CLI display.

| Title | Gold chapter | Model top-1 | Score | Human choice |
|-------|--------------|-------------|------:|--------------|
| Chills (without fever) | Symptoms, Signs, Ill-defined Conditions | Symptoms, Signs, Ill-defined Conditions | 0.515 | rank 1 |
| Malignant neoplasm of parietal lobe | Neoplasms | Neoplasms | 0.454 | rank 1 |
| Bagassosis | Respiratory System | Congenital Anomalies | 0.260 | rank 3 (Respiratory System) |
| Sickle-cell trait | Diseases of the Blood | Symptoms, Signs, Ill-defined Conditions | 0.291 | rank 2 (Diseases of the Blood) |
| Personal history of malignant neoplasm of eye | Supplementary V Codes | Neoplasms | 0.483 | rank 2 (Supplementary V Codes) |
| Endocrine disorder arising from mental factors | Mental Disorders | Endocrine, Nutritional, Metabolic, Immunity | 0.491 | rank 1 |

This is a separate 27-row sample from the earlier dictionary pipeline, distinct from the 95-item review above. `--review` uses MiniLM predictions when MiniLM is run; otherwise it uses ClinicalBERT. The CLI accepts `1` / `2` / `3` to select a predicted chapter, `s` to skip, and `q` to quit. The correct answer is not shown before the reviewer makes a choice.

---

## Data

All three MIMIC-III CSV files in `data/raw/` are byte-identical to the corresponding tables in [MIMIC-III Clinical Database Demo v1.4](https://doi.org/10.13026/C2HM2Q) on PhysioNet. SHA-256 checksums match the published `SHA256SUMS.txt`.

| File | Rows | Role in this repo |
|------|------|-------------------|
| `data/raw/D_ICD_DIAGNOSES.csv` | 14,567 | ICD-9 dictionary used by `main.py`. Columns: `row_id`, `icd9_code`, `short_title`, `long_title`. |
| `data/raw/DIAGNOSES_ICD.csv` | 1,761 | Demo diagnosis assignments for 100 `subject_id` values and 129 `hadm_id` values. Joined to admissions on `hadm_id`. |
| `data/raw/ADMISSIONS.csv` | 129 | Demo hospital admissions. The free-text `diagnosis` column is the input for `--source admissions`. |

`ADMISSIONS.csv` was downloaded from [PhysioNet MIMIC-III Clinical Database Demo v1.4](https://physionet.org/files/mimiciii-demo/1.4/ADMISSIONS.csv). Its SHA-256 checksum, verified against the published [SHA256SUMS.txt](https://physionet.org/files/mimiciii-demo/1.4/SHA256SUMS.txt), is `487e0b87cc81472cc2eb9ee911b3493c39e15d32e8230cec559907060c009b1c`.

The MIMIC-III demo data, including `ADMISSIONS.csv`, are distributed under the [Open Data Commons Open Database License v1.0](https://physionet.org/content/mimiciii-demo/view-license/1.4/) (ODbL).

The same directory contains files from the [CMS 2018 ICD-9-CM to ICD-10-CM diagnosis GEMs](https://www.cms.gov/files/document/2018-i9-gem-txt.txt) (`2018_I9gem.txt`) and the [CMS 2018 ICD-10-CM code descriptions](https://www.cms.gov/Medicare/Coding/ICD10/Downloads/2018-ICD-10-Code-Descriptions.zip) (`icd10cm_codes_2018.txt`). CMS is a U.S. federal agency; these files are U.S. government publications. FY2018 applies to October 1, 2017 through September 30, 2018. Sources and checksums are recorded in [`data/raw/SOURCES.md`](data/raw/SOURCES.md).

| File | SHA-256 |
|---|---|
| `data/raw/ADMISSIONS.csv` | `487e0b87cc81472cc2eb9ee911b3493c39e15d32e8230cec559907060c009b1c` |
| `data/raw/DIAGNOSES_ICD.csv` | `74dc979906bc2172f0cf025271dcd44c7cd52506b297e4b36e63dd40dce923da` |
| `data/raw/D_ICD_DIAGNOSES.csv` | `12c0b0b4b814557c018a630fff42521ed65c8b7491268e70f85cc246f0f27c9e` |
| `data/raw/2018_I9gem.txt` | `44f4079c698efa2c0a8cc159f70075cf6cf23277fdd35ae3416b2bc516652ce3` |
| `data/raw/icd10cm_codes_2018.txt` | `fc670bc1069e053e774e3a351876da101813c28e617f884b5b23af84622e4cf9` |

The three MIMIC-III checksums match the published [PhysioNet SHA256SUMS.txt](https://physionet.org/files/mimiciii-demo/1.4/SHA256SUMS.txt).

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

The MIMIC-III demo excludes free-text clinical notes. The default evaluation is a dictionary-title retrieval task; `--source admissions` evaluates the free-text admission diagnosis field.

---

## Design choices

**Clinical negations.** `src/preprocess.py` keeps tokens such as `no`, `denies`, and `without`. The dictionary normalizer skips punctuation and whitespace and otherwise keeps lowercased tokens.

**Two embedding models.** MiniLM is the general sentence-transformers baseline. Bio_ClinicalBERT uses mean pooling over `emilyalsentzer/Bio_ClinicalBERT` hidden states, then L2 normalization.

---

## Repository layout

| Path | Description |
|------|-------------|
| `main.py` | CLI entry point for single predictions, admissions evaluation, and dictionary evaluation |
| `src/admissions.py` | Admission data loading, preprocessing, code index, and admissions evaluation |
| `src/predict.py` | Single-diagnosis prediction and confidence routing |
| `src/llm_layer.py` | Optional Step 2 LLM rewrite, constrained selection, verification, and routing |
| `src/coding_rules.py` | ICD-9-CM sequencing checks |
| `src/clinical_abbreviations.py` | General clinical abbreviations |
| `src/non_diagnosis_terms.py` | Non-diagnosis workflow terms removed before retrieval |
| `src/icd10_crosswalk.py` | CMS ICD-9-CM to ICD-10-CM lookup |
| `src/preprocess.py` | Dictionary text cleaning, spaCy normalization, ICD-9 chapter labels |
| `src/embedder.py` | MiniLM and Bio_ClinicalBERT encoders; chapter prototype index |
| `src/retriever.py` | Cosine-similarity top-k retrieval |
| `src/evaluator.py` | Top-1 / Top-3 accuracy, macro F1, classification report, confusion matrix |
| `src/human_review.py` | Dictionary CLI review session and CSV audit log |
| `scripts/` | Fixed-guess baseline, local blind review pages, Step 2 LLM admissions run, review scoring, and re-scoring with the sequencing check |
| `tests/` | Unit and integration tests |
| `data/raw/` | MIMIC-III demo data, CMS crosswalk files, and `SOURCES.md` |
| `results/` | Saved evaluation metrics, predictions, review annotations, confusion matrices, the Step 2 LLM run, and `llm_layer_review.html` |
| `requirements.txt` | Python dependencies |
| `LICENSE` | MIT License |

---

## Reproducibility

- Split: `train_test_split(..., test_size=0.2, random_state=42, stratify=chapter)` → 11,653 train / 2,914 test titles.
- Dictionary evaluation text: spaCy-normalized `long_title` (`norm_text`).
- Retrieval: L2-normalized embeddings; cosine similarity equals the dot product.
- ClinicalBERT encoding: mean pooling, `max_length=128`, batch size 32.
- ClinicalBERT loading converts the published `pytorch_model.bin` checkpoint to `model.safetensors` in the local Hugging Face cache, then loads that file. This keeps the original Bio_ClinicalBERT weights usable on current PyTorch.
- MiniLM encoding: `sentence-transformers` with `normalize_embeddings=True`.
- Dictionary metrics in `results/*_eval.json` are rounded to 4 decimal places by `src/evaluator.py`.
- Re-running `python main.py` regenerates the dictionary JSON files and confusion-matrix PNGs in `results/`.

Data citation: Johnson, A., Pollard, T., & Mark, R. (2019). MIMIC-III Clinical Database Demo (version 1.4). PhysioNet. https://doi.org/10.13026/C2HM2Q

---

## License

Code in this repository is released under the [MIT License](LICENSE). The MIMIC-III demo tables remain subject to the [Open Data Commons Open Database License v1.0](https://physionet.org/content/mimiciii-demo/view-license/1.4/). The CMS crosswalk and code description files are U.S. government publications; see [`data/raw/SOURCES.md`](data/raw/SOURCES.md).
