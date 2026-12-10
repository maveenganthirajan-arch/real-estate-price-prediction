import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

APP_DIR = Path(__file__).resolve().parent  # works no matter which folder the host starts us from
MODEL_PATH = APP_DIR / "fraud_model.joblib"
SAMPLE_PATH = APP_DIR / "sample_transactions_to_upload.csv"
MAX_TABLE_ROWS = 1000  # rows drawn on screen; downloads always contain every row

st.set_page_config(page_title="Credit Card Fraud Detector", page_icon="💳", layout="wide")
st.title("💳 Credit Card Fraud Detector")


# ---------------------------------------------------------------- load the model
@st.cache_resource(show_spinner="Loading model...")
def load_bundle():
    bundle = joblib.load(MODEL_PATH)
    bundle["model"].n_jobs = 2  # predictable on small hosts that report many CPU cores
    return bundle


if not MODEL_PATH.exists():
    st.error("**The trained model file (`fraud_model.joblib`) is not in this deployment.**")
    st.markdown(
        "The model is not created by the website itself. Create it once on your own computer, "
        "then upload it to GitHub next to `app.py`:"
    )
    st.code(
        "pip install -r requirements.txt\n"
        "python train_model.py\n"
        "git add fraud_model.joblib metrics.json sample_transactions_to_upload.csv\n"
        'git commit -m "Add trained model"\n'
        "git push",
        language="bash",
    )
    st.caption("Then reboot / redeploy the app. See README.md for details.")
    st.stop()

try:
    bundle = load_bundle()
    model, FEATURES, m = bundle["model"], list(bundle["features"]), bundle["metrics"]
except Exception as exc:
    st.error("The saved model could not be loaded. It was most likely created with a "
             "different scikit-learn / NumPy version than the one installed on this website.")
    st.markdown("**Fix:** install the packages from `requirements.txt` on your computer, run "
                "`python train_model.py` again, commit the new `fraud_model.joblib`, and redeploy.")
    st.code(f"{type(exc).__name__}: {exc}", language="text")
    st.stop()

built_with = bundle.get("versions", {}).get("scikit_learn")
if built_with and built_with != sklearn.__version__:
    st.error(f"This model was trained with scikit-learn {built_with}, but this website runs "
             f"scikit-learn {sklearn.__version__}. Results from a mismatched model can be wrong, "
             "so predictions are switched off.")
    st.markdown("**Fix:** make sure `requirements.txt` is what the website installs, re-run "
                "`python train_model.py` with those same versions, commit the new "
                "`fraud_model.joblib`, and redeploy.")
    st.stop()

# ------------------------------------------------------------------ the sidebar
with st.sidebar:
    st.header("Model")
    st.caption(f"Random Forest · {m['dataset']}")
    st.metric("Precision (test)", m["precision"])
    st.metric("Recall (test)", m["recall"])
    st.metric("F1 (test)", m["f1"])
    st.metric("PR-AUC (test)", m["pr_auc"])
    tuned = float(m["threshold"])
    threshold = st.slider(
        "Fraud threshold", min(0.05, tuned), max(0.95, tuned), tuned, 0.01,
        help="Lower = catch more fraud but more false alarms. Starts at the value tuned for F1.",
    )


# --------------------------------------------------------------- file handling
class InputError(Exception):
    """A problem with the uploaded file that we can explain to the user."""


class MissingColumns(InputError):
    def __init__(self, missing, found):
        super().__init__(f"{len(missing)} of {len(FEATURES)} required columns are missing.")
        self.missing, self.found = missing, found


CANON = {f.lower(): f for f in FEATURES + ["Class"]}
POSITIVE = ["1", "1.0", "fraud", "fraudulent", "true", "yes", "y"]
NEGATIVE = ["0", "0.0", "genuine", "legit", "legitimate", "normal", "false", "no", "n"]
LABEL_MAP = {**dict.fromkeys(POSITIVE, 1), **dict.fromkeys(NEGATIVE, 0)}


@st.cache_data(show_spinner="Reading file...", max_entries=3)
def parse_csv(raw: bytes) -> pd.DataFrame:
    if not raw.strip():
        raise InputError("The file is empty.")
    head = raw[:65536].decode("utf-8-sig", errors="replace")
    first_line = next((ln for ln in head.splitlines() if ln.strip()), "")
    delim = max([",", ";", "\t", "|"], key=first_line.count)  # auto-detect the delimiter
    if first_line.count(delim) == 0:
        delim = ","
    for encoding in ("utf-8-sig", "latin-1"):  # latin-1 accepts any byte, so this always ends
        try:
            return pd.read_csv(io.BytesIO(raw), sep=delim, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
            raise InputError(f"This does not look like a valid CSV file ({exc}).") from exc
    raise InputError("Could not read the file's text encoding.")  # pragma: no cover


@st.cache_data(show_spinner="Scoring transactions...", max_entries=3)
def score_file(raw: bytes) -> dict:
    """Parse + validate + predict. Cached, so moving the threshold slider is instant."""
    df = parse_csv(raw).copy()
    df.columns = [CANON.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]

    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise MissingColumns(missing, list(df.columns))
    if df.columns.duplicated().any():
        dup = sorted(set(df.columns[df.columns.duplicated()]))
        raise InputError(f"Some column names appear more than once: {dup}. Remove the duplicates.")
    if df.empty:
        raise InputError("The file has column headers but no transaction rows.")

    # Anything non-numeric ("$12.50", "n/a", blanks) becomes NaN and that row is skipped, not guessed at.
    feats = df[FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    unusable = feats.isna().any(axis=1).to_numpy()
    bad_cols = feats.isna().sum()
    bad_cols = bad_cols[bad_cols > 0].sort_values(ascending=False)
    bad_summary = ", ".join(f"{c} ({n:,})" for c, n in bad_cols.head(4).items())
    if unusable.all():
        raise InputError("No row has valid numbers in all 30 feature columns. Columns with "
                         f"problems: {bad_summary}. Values must be plain numbers (no currency "
                         "symbols, text or blanks).")

    proba = np.full(len(df), np.nan)
    proba[~unusable] = model.predict_proba(feats[~unusable])[:, 1]

    labels, n_bad_labels = None, 0
    if "Class" in df.columns:
        labels = df["Class"].astype(str).str.strip().str.lower().map(LABEL_MAP).to_numpy(dtype=float)
        n_bad_labels = int(np.isnan(labels[~unusable]).sum())

    out = df.copy()
    out["fraud_probability"] = np.round(proba, 4)
    return dict(df=out, proba=proba, unusable=unusable, bad_summary=bad_summary,
                labels=labels, n_bad_labels=n_bad_labels)


# --------------------------------------------------------------- choose the data
st.write("Upload a CSV with columns **Time, V1–V28, Amount** "
         "(optional **Class** column to score the results).")
upload = st.file_uploader("Transactions CSV", type=["csv", "tsv", "txt"])
raw = None
if upload is not None:
    raw = upload.getvalue()
elif SAMPLE_PATH.exists():
    if st.button("Use the bundled sample file"):
        st.session_state["use_sample"] = True
    if st.session_state.get("use_sample"):
        raw = SAMPLE_PATH.read_bytes()
        st.caption("Showing results for the bundled sample file.")

if raw is None:
    st.stop()

try:
    res = score_file(raw)
except MissingColumns as exc:
    st.error(f"This file doesn't match the model's input format. {exc}")
    st.write("**Missing:**", ", ".join(exc.missing))
    st.write("**Columns found in your file:**", ", ".join(map(str, exc.found)) or "(none)")
    st.info("This model was trained on the ULB dataset, whose inputs are **Time, V1-V28, Amount**. "
            "V1-V28 are anonymised PCA components produced by the original bank, so they cannot be "
            "computed from ordinary fields like merchant, card number or date. Upload a file in the "
            "same format (e.g. the bundled sample file, or rows from Kaggle's `creditcard.csv`). "
            "To score your own column layout, a new model must be trained on your own labelled data.")
    st.stop()
except InputError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # last resort: show something readable instead of a raw traceback
    st.error("Something unexpected went wrong while processing this file.")
    st.code(f"{type(exc).__name__}: {exc}", language="text")
    st.stop()

# ------------------------------------------------------- apply threshold, show results
out, proba, unusable = res["df"].copy(), res["proba"], res["unusable"]
flagged = (~unusable) & (proba >= threshold)
out["prediction"] = np.where(unusable, "Not scored", np.where(flagged, "Fraud", "Genuine"))

n_f, n_skip = int(flagged.sum()), int(unusable.sum())
c1, c2, c3 = st.columns(3)
c1.metric("Transactions", f"{len(out):,}")
c2.metric("Flagged fraud", f"{n_f:,}")
c3.metric("Genuine", f"{len(out) - n_f - n_skip:,}")
if n_skip:
    st.warning(f"{n_skip:,} row(s) were skipped (marked 'Not scored') because of missing or "
               f"non-numeric values. Columns affected: {res['bad_summary']}.")

if res["labels"] is not None:
    labels = res["labels"]
    usable = (~unusable) & ~np.isnan(labels)
    st.subheader("Model scores on your uploaded file (using the Class labels)")
    if not usable.any():
        st.info("The Class column has no usable labels. Use 1 / 0 (or fraud / genuine) to see scores.")
    else:
        y = labels[usable].astype(int)
        p = (proba[usable] >= threshold).astype(int)
        a, b, c, d = st.columns(4)
        a.metric("Precision", round(precision_score(y, p, zero_division=0), 3))
        b.metric("Recall", round(recall_score(y, p, zero_division=0), 3))
        c.metric("F1", round(f1_score(y, p, zero_division=0), 3))
        if len(np.unique(y)) == 2:
            d.metric("PR-AUC", round(average_precision_score(y, proba[usable]), 3),
                     help="Threshold-independent score of how well fraud is ranked above genuine.")
        else:
            d.metric("PR-AUC", "n/a", help="Needs both fraud and genuine rows in the file.")
        if res["n_bad_labels"]:
            st.caption(f"{res['n_bad_labels']:,} row(s) with a blank or unrecognised Class value "
                       "were left out of these scores.")

choice = st.radio("Show / download:", ["Fraud only", "Genuine only", "All transactions"], horizontal=True)
view = out.assign(_p=proba).sort_values("_p", ascending=False, na_position="last").drop(columns="_p")
if choice == "Fraud only":
    view, fname = view[view.prediction == "Fraud"], "fraud_transactions.csv"
elif choice == "Genuine only":
    view, fname = view[view.prediction == "Genuine"], "genuine_transactions.csv"
else:
    fname = "all_predictions.csv"

st.subheader(f"{choice} ({len(view):,} rows)")
if view.empty:
    st.info("No transactions in this selection at the current threshold.")
else:
    st.dataframe(view.head(MAX_TABLE_ROWS))
    if len(view) > MAX_TABLE_ROWS:
        st.caption(f"Showing the top {MAX_TABLE_ROWS:,} rows by fraud probability. "
                   "The download contains all rows.")
    st.download_button(f"⬇️ Download: {choice}", view.to_csv(index=False).encode(), fname, "text/csv")
