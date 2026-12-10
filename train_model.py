"""
Train the credit-card fraud model on the original ULB / Kaggle dataset.

    python train_model.py                     # download the dataset (once) and train
    python train_model.py --data my.csv       # use your own copy of creditcard.csv
    python train_model.py --trees 100         # smaller / faster model (smaller .joblib file)

Outputs (all next to this script, and all of them must be committed to GitHub):
    fraud_model.joblib                   the trained model + threshold + metrics
    metrics.json                         test-set metrics
    sample_transactions_to_upload.csv    held-out rows you can upload to the website

The raw dataset goes to data/creditcard.csv. It is ~150 MB and is git-ignored on purpose:
GitHub rejects files over 100 MB, and the website does not need it.
"""
import argparse
import json
import platform
import sys
import urllib.request
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent          # outputs always land next to the script,
DEFAULT_DATA = ROOT / "data" / "creditcard.csv"  # no matter which folder you run it from
MODEL_FILE = ROOT / "fraud_model.joblib"
METRICS_FILE = ROOT / "metrics.json"
SAMPLE_FILE = ROOT / "sample_transactions_to_upload.csv"

MIRRORS = [
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv",
]
EXPECTED_ROWS = 284_807
FEATURES = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
REQUIRED_COLUMNS = FEATURES + ["Class"]
SEED = 42
GITHUB_LIMIT_MB = 100


# --------------------------------------------------------------------------- data
def validate_dataset(path):
    """Reject truncated or wrong CSV files before training."""
    path = Path(path)
    if not path.is_file():
        raise ValueError("file does not exist")
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {missing}")
    if len(df) != EXPECTED_ROWS:
        raise ValueError(f"incomplete dataset: expected {EXPECTED_ROWS:,} rows, found {len(df):,}")
    if df[FEATURES].isna().any().any():
        raise ValueError("feature columns contain missing values")
    if not df["Class"].isin([0, 1]).all():
        raise ValueError("Class column must contain only 0 and 1")
    return df


def download(url, dest):
    """Download with a timeout and a progress readout; fail loudly if truncated."""
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (fraud-detection-project)"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dest, "wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done, last_pct = 0, -1
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                pct = int(done * 100 / total)
                if pct != last_pct and pct % 5 == 0:
                    print(f"  {pct:3d}%  ({done / 1e6:.0f} / {total / 1e6:.0f} MB)", flush=True)
                    last_pct = pct
        if total and done != total:
            raise IOError(f"download truncated: got {done:,} of {total:,} bytes")


def manual_download_help():
    return (
        "\nAutomatic download did not complete.\n"
        "Download creditcard.csv from https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud\n"
        "(unzip it), then run ONE of:\n"
        f"  - put it at  {DEFAULT_DATA}  and run:  python train_model.py\n"
        "  - or keep it anywhere and run:  python train_model.py --data path/to/creditcard.csv\n"
        f"The complete file has {EXPECTED_ROWS:,} rows."
    )


def get_data(custom_path=None):
    if custom_path:  # the user told us exactly which file to use: never delete / replace it
        print(f"Validating {custom_path}")
        try:
            return validate_dataset(custom_path)
        except Exception as exc:
            sys.exit(f"\n{custom_path} cannot be used: {exc}\n{manual_download_help()}")

    DEFAULT_DATA.parent.mkdir(parents=True, exist_ok=True)
    tmp = DEFAULT_DATA.with_name(DEFAULT_DATA.name + ".download")

    if DEFAULT_DATA.exists():
        try:
            print(f"Validating existing dataset: {DEFAULT_DATA}")
            return validate_dataset(DEFAULT_DATA)
        except Exception as exc:
            bad = DEFAULT_DATA.with_name(DEFAULT_DATA.name + ".invalid")
            print(f"Existing dataset is incomplete/invalid: {exc}\nMoving it to {bad.name} and re-downloading.")
            DEFAULT_DATA.replace(bad)

    tmp.unlink(missing_ok=True)
    for url in MIRRORS:
        try:
            print(f"Downloading dataset from {url}\n  (about 151 MB - keep the connection active)")
            download(url, tmp)
            df = validate_dataset(tmp)
            tmp.replace(DEFAULT_DATA)
            print(f"Dataset downloaded and validated: {len(df):,} rows.")
            return df
        except Exception as exc:
            print(f"Download/validation failed: {exc}")
            tmp.unlink(missing_ok=True)

    sys.exit(manual_download_help())


# ------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser(description="Train the credit-card fraud model.")
    ap.add_argument("--data", help="path to your own copy of creditcard.csv (skips the download)")
    ap.add_argument("--trees", type=int, default=150, help="number of trees (default 150)")
    args = ap.parse_args()

    df = get_data(args.data).drop_duplicates()
    print(f"{len(df):,} transactions, {int(df.Class.sum())} fraud ({df.Class.mean():.3%})")

    X, y = df[FEATURES], df["Class"]
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

    print(f"Training Random Forest ({args.trees} trees) - this can take a few minutes ...")
    model = RandomForestClassifier(
        n_estimators=args.trees,
        max_depth=14,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(X_tr, y_tr)

    # Pick the decision threshold that maximises F1 on the VALIDATION set only.
    p, r, t = precision_recall_curve(y_val, model.predict_proba(X_val)[:, 1])
    f1s = 2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1] + 1e-12)
    threshold = float(t[np.argmax(f1s)])

    # Report on the untouched TEST set.
    proba = model.predict_proba(X_te)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
    metrics = dict(
        threshold=round(threshold, 4),
        precision=round(precision_score(y_te, pred, zero_division=0), 4),
        recall=round(recall_score(y_te, pred, zero_division=0), 4),
        f1=round(f1_score(y_te, pred, zero_division=0), 4),
        pr_auc=round(average_precision_score(y_te, proba), 4),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
        train_rows=len(X_tr), test_rows=len(X_te),
        dataset="ULB Credit Card Fraud (real)",
    )
    print(json.dumps(metrics, indent=2))

    # Record the library versions: the website refuses to use a model built with a
    # different scikit-learn, instead of silently returning wrong answers.
    versions = dict(
        python=platform.python_version(),
        scikit_learn=sklearn.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
    )
    joblib.dump(
        dict(model=model, threshold=threshold, features=FEATURES, metrics=metrics, versions=versions),
        MODEL_FILE,
        compress=3,
    )
    METRICS_FILE.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    te = pd.concat([X_te, y_te], axis=1)
    sample = pd.concat([
        te[te.Class == 1].sample(min(40, int(y_te.sum())), random_state=SEED),
        te[te.Class == 0].sample(460, random_state=SEED),
    ]).sample(frac=1, random_state=SEED)
    sample.to_csv(SAMPLE_FILE, index=False)

    size_mb = MODEL_FILE.stat().st_size / 1e6
    print(f"\nSaved {MODEL_FILE.name} ({size_mb:.1f} MB), {METRICS_FILE.name}, {SAMPLE_FILE.name}")
    print(f"Built with: {versions}")
    if size_mb > GITHUB_LIMIT_MB * 0.95:
        print(f"\n!! {MODEL_FILE.name} is too big for GitHub (limit {GITHUB_LIMIT_MB} MB). "
              f"Re-run with fewer trees, e.g.:  python train_model.py --trees 80")
    elif size_mb > 50:
        print(f"\nNote: GitHub shows a warning for files over 50 MB; it still works "
              f"(hard limit is {GITHUB_LIMIT_MB} MB). `--trees 100` makes the file smaller.")

    print("\nNEXT STEP - publish the model with your code:")
    print("  git add fraud_model.joblib metrics.json sample_transactions_to_upload.csv")
    print('  git commit -m "Add trained model" && git push')


if __name__ == "__main__":
    main()
