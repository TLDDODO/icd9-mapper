# Data sources

## CMS FY2018 ICD-10-CM and diagnosis GEMs

ICD-10-CM codes and names shown by this project come from the official CMS 2018 crosswalk; they are not predicted directly by the model. All accuracy metrics use ICD-9 labels only.

CMS is a U.S. federal agency; these files are U.S. government publications. FY2018 applies to October 1, 2017 through September 30, 2018.

| File | Source | Entries | SHA-256 |
|---|---|---:|---|
| `2018_I9gem.txt` | [CMS 2018 ICD-9-CM to ICD-10-CM diagnosis GEMs](https://www.cms.gov/files/document/2018-i9-gem-txt.txt) | 24,860 mapping rows; 14,567 source codes | `44f4079c698efa2c0a8cc159f70075cf6cf23277fdd35ae3416b2bc516652ce3` |
| `icd10cm_codes_2018.txt` | Extracted unchanged from [CMS 2018 ICD-10 Code Descriptions ZIP](https://www.cms.gov/Medicare/Coding/ICD10/Downloads/2018-ICD-10-Code-Descriptions.zip) | 71,704 codes | `fc670bc1069e053e774e3a351876da101813c28e617f884b5b23af84622e4cf9` |

The description archive SHA-256 is `d4954a3fa02e0bfbecb10b20864198dfa50862ded93f2d9d7313e9fe07ef0dfc`.

GEM flags, in order: approximate, no map, combination, scenario, choice list. See [CMS FY2018 GEM documentation](https://www.cms.gov/files/document/diagnosis-code-set-general-equivalence-mappings-fy2018-pdf.pdf).

## MIMIC-III Clinical Database Demo v1.4

`ADMISSIONS.csv`, `DIAGNOSES_ICD.csv`, and `D_ICD_DIAGNOSES.csv` are from [PhysioNet MIMIC-III Clinical Database Demo v1.4](https://physionet.org/content/mimiciii-demo/1.4/), under the [Open Database License v1.0](https://physionet.org/content/mimiciii-demo/view-license/1.4/).

`ADMISSIONS.csv`: [download](https://physionet.org/files/mimiciii-demo/1.4/ADMISSIONS.csv), SHA-256 `487e0b87cc81472cc2eb9ee911b3493c39e15d32e8230cec559907060c009b1c`.
