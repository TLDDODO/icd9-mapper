"""
main.py
-------
Full ICD-9 chapter mapping pipeline.

Steps:
  1. Load and preprocess D_ICD_DIAGNOSES.csv
  2. Add chapter labels via ICD-9 code ranges
  3. Train/test split (80/20)
  4. Build chapter embedding index
  5. Run retrieval with MiniLM + ClinicalBERT
  6. Evaluate both models, save results
  7. Optional: launch human review session

Usage:
    python main.py                   # full run, both models
    python main.py --model minilm    # MiniLM only (faster)
    python main.py --review          # human review session only
    python main.py --source admissions  # admission diagnosis to ICD-9 codes
    python main.py --predict "STROKE/TIA"  # single diagnosis prediction
"""

import argparse
import sys
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

sys.path.insert(0, "src")

from preprocess import load_spacy_model, preprocess_dataframe, add_chapter_labels
from embedder import MiniLMEmbedder, ClinicalBERTEmbedder, build_chapter_index
from retriever import batch_retrieve
from evaluator import evaluate_model, compare_models
from human_review import run_review_session


# ── Config ────────────────────────────────────────────────────────────────────

DATA_PATH = "data/raw/D_ICD_DIAGNOSES.csv"
RESULTS_DIR = "results"
TEST_SIZE = 0.2
RANDOM_STATE = 42
TOP_K = 3


def load_data() -> pd.DataFrame:
    print(f"[Main] Loading {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    print(f"[Main] Loaded {len(df)} ICD entries.")

    # Add chapter labels
    df = add_chapter_labels(df, icd_col="icd9_code")

    # Remove unknowns
    unknown_count = (df["chapter"] == "Unknown").sum()
    if unknown_count > 0:
        print(f"[Main] Removing {unknown_count} entries with unknown chapter.")
    df = df[df["chapter"] != "Unknown"].reset_index(drop=True)

    print(f"[Main] {len(df)} entries with valid chapter labels.")
    print(f"[Main] Chapter distribution:")
    print(df["chapter"].value_counts().to_string())
    return df


def run_pipeline(use_minilm: bool = True,
                 use_clinicalbert: bool = True,
                 run_review: bool = False):

    Path(RESULTS_DIR).mkdir(exist_ok=True)

    # ── Step 1: Load and preprocess data ─────────────────────────────────────
    df = load_data()

    print("\n[Main] Running spaCy preprocessing...")
    nlp = load_spacy_model()
    df = preprocess_dataframe(df, text_col="long_title", nlp=nlp)

    # ── Step 2: Train/test split ──────────────────────────────────────────────
    train_df, test_df = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df["chapter"]
    )
    print(f"\n[Main] Split: {len(train_df)} train / {len(test_df)} test")

    # Use norm_text as input to models
    test_texts = test_df["norm_text"].tolist()
    true_labels = test_df["chapter"].tolist()

    all_metrics = []

    # ── Step 3: MiniLM ────────────────────────────────────────────────────────
    if use_minilm:
        print("\n" + "="*50)
        print("MODEL 1: MiniLM (sentence-transformers)")
        print("="*50)
        minilm = MiniLMEmbedder()
        chapter_names, chapter_embs = build_chapter_index(minilm)
        minilm_preds = batch_retrieve(test_texts, minilm, chapter_names, chapter_embs, k=TOP_K)
        metrics = evaluate_model(true_labels, minilm_preds, "MiniLM", RESULTS_DIR)
        all_metrics.append(metrics)

    # ── Step 4: ClinicalBERT ──────────────────────────────────────────────────
    if use_clinicalbert:
        print("\n" + "="*50)
        print("MODEL 2: Bio_ClinicalBERT (transformers)")
        print("="*50)
        clinbert = ClinicalBERTEmbedder()
        chapter_names, chapter_embs = build_chapter_index(clinbert)
        bert_preds = batch_retrieve(test_texts, clinbert, chapter_names, chapter_embs, k=TOP_K)
        metrics = evaluate_model(true_labels, bert_preds, "ClinicalBERT", RESULTS_DIR)
        all_metrics.append(metrics)

    # ── Step 5: Compare ───────────────────────────────────────────────────────
    if len(all_metrics) > 1:
        compare_models(all_metrics)

    # ── Step 6: Human review (optional) ──────────────────────────────────────
    if run_review:
        print("\n[Main] Starting human review session...")
        # Use MiniLM predictions for review if available
        if use_minilm:
            review_preds = minilm_preds
        elif use_clinicalbert:
            review_preds = bert_preds
        else:
            print("[Main] No model run, skipping review.")
            return

        run_review_session(
            test_df.reset_index(drop=True),
            review_preds,
            text_col="long_title",
            label_col="chapter"
        )

    print(f"\n[Main] All done. Results saved to ./{RESULTS_DIR}/")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ICD-9 Chapter Mapping Pipeline")
    parser.add_argument(
        "--model",
        choices=["minilm", "clinicalbert", "both"],
        default=None,
        help="Embedding model (default: minilm for admissions and prediction; both for dictionary evaluation)"
    )
    parser.add_argument(
        "--review",
        action="store_true",
        help="Launch human review session after evaluation"
    )
    parser.add_argument(
        "--source",
        choices=["dictionary", "admissions"],
        default="dictionary",
        help="Evaluation source: ICD dictionary titles (default) or admission diagnoses"
    )
    parser.add_argument(
        "--predict", "--query",
        dest="predict",
        metavar="TEXT",
        help="Predict ICD-9 codes for a single free-text diagnosis"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Top-1 score threshold for single-query routing (default: 0.92). "
             "Scores at or above it are labeled high confidence; others need review. "
             "Both tiers require human confirmation."
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print single-query prediction as JSON"
    )
    parser.add_argument(
        "--run-name",
        default="after_nondiag",
        help="Suffix for admissions result files (default: after_nondiag)"
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Enable Step 2 LLM layer (rewrite + 20-candidate retrieval + constrained select + verify)"
    )
    parser.add_argument(
        "--llm-base-url",
        default=None,
        help="OpenAI-compatible API base URL (default: https://api.deepseek.com/v1)"
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="LLM model name (default: deepseek-chat)"
    )
    parser.add_argument(
        "--llm-api-key-env",
        default=None,
        help="Environment variable holding the LLM API key (default: DEEPSEEK_API_KEY)"
    )
    args = parser.parse_args()

    if args.predict is not None:
        if args.model == "both":
            parser.error("--predict supports --model minilm or --model clinicalbert")
        if args.review:
            parser.error("--review cannot be combined with --predict")
        from predict import DEFAULT_THRESHOLD, predict, print_prediction
        threshold = DEFAULT_THRESHOLD if args.threshold is None else args.threshold
        try:
            result = predict(
                args.predict,
                model=args.model or "minilm",
                threshold=threshold,
                use_llm=args.use_llm,
                llm_base_url=args.llm_base_url,
                llm_model=args.llm_model,
                llm_api_key_env=args.llm_api_key_env,
            )
        except ValueError as exc:
            parser.error(str(exc))
        print_prediction(result, as_json=args.json)
        sys.exit(0)

    if args.threshold is not None or args.json or args.use_llm or args.llm_base_url or args.llm_model or args.llm_api_key_env:
        parser.error("--threshold, --json, and --use-llm/--llm-* require --predict")

    if args.model is None:
        args.model = "minilm" if args.source == "admissions" else "both"

    if args.source == "admissions":
        if args.review:
            parser.error("--review is only supported with --source dictionary")
        from admissions import run_admissions
        run_admissions(
            use_minilm=(args.model in ["minilm", "both"]),
            use_clinicalbert=(args.model in ["clinicalbert", "both"]),
            results_dir=RESULTS_DIR,
            run_name=args.run_name,
        )
        sys.exit(0)

    run_pipeline(
        use_minilm=(args.model in ["minilm", "both"]),
        use_clinicalbert=(args.model in ["clinicalbert", "both"]),
        run_review=args.review
    )
