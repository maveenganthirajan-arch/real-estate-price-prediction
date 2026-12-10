# Credit Card Fraud Detection

A Streamlit web app that scores credit-card transactions with a Random Forest trained on the
ULB / Kaggle dataset. Upload a CSV (`Time, V1-V28, Amount`, optional `Class`) -> fraud / genuine
predictions -> download the results.

## The one thing to know

The website **cannot create its own model**. You train it **once on your computer**, then put the
resulting `fraud_model.joblib` on GitHub next to `app.py`. Without that file the deployed site only
shows a "model not found" page.

## 1. Train the model (once, on your computer)

Any Python from 3.11 to 3.14 works.

    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python train_model.py

This downloads the dataset (~151 MB, into `data/`), trains for a few minutes, and creates:

| File | Purpose |
|---|---|
| `fraud_model.joblib` | the trained model (**required** by the website) |
| `metrics.json` | test-set metrics |
| `sample_transactions_to_upload.csv` | held-out rows to try on the website |

If the automatic download fails, download `creditcard.csv` from
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and run
`python train_model.py --data path/to/creditcard.csv`.

Try it locally: `streamlit run app.py`

## 2. Put it on GitHub

Commit these files: `app.py`, `train_model.py`, `requirements.txt`, `README.md`, `Procfile`,
`.python-version`, `.gitignore`, `.streamlit/config.toml`, **`fraud_model.joblib`**,
`metrics.json`, `sample_transactions_to_upload.csv`.

    git add .
    git commit -m "Fraud detector with trained model"
    git push

* **Never commit `data/creditcard.csv`.** It is over 100 MB and GitHub will reject the push.
  `.gitignore` already excludes the `data/` folder.
* If you upload through the GitHub website (drag and drop) the limit is 25 MB per file. If
  `fraud_model.joblib` is bigger, use `git push` as above, or train a smaller model with
  `python train_model.py --trees 80`. The file size is printed when training finishes.

## 3. Deploy

**Streamlit Community Cloud** (easiest): share.streamlit.io -> *Create app* -> pick your repo,
branch, and main file `app.py`. Under *Advanced settings* choose Python 3.12 (3.11, 3.13 and 3.14
also work). This host ignores `runtime.txt` / `.python-version`; the Advanced-settings dropdown is
the only place its Python version is set.

**Render / Railway / Heroku-style hosts**: the `Procfile` is included. Build command
`pip install -r requirements.txt`; start command (if the host asks for one):

    streamlit run app.py --server.port=$PORT --server.address=0.0.0.0

`.python-version` (3.12) is picked up by hosts that support it, such as Heroku.

## Troubleshooting

| What you see | Cause and fix |
|---|---|
| "The trained model file is not in this deployment" | `fraud_model.joblib` is not on GitHub. Do step 1, then step 2. |
| "model was trained with scikit-learn X but this website runs Y" | The model and the website use different library versions. Re-run `python train_model.py` after `pip install -r requirements.txt`, commit the new `fraud_model.joblib`. |
| Build fails while installing packages | Make sure `requirements.txt` is the one in this project. Its exact pins install on Python 3.11-3.14. |
| `git push` rejected: file larger than 100 MB | `data/creditcard.csv` was committed. Remove it: `git rm --cached -r data` then commit again. |
| Upload says columns are missing | The file must contain `Time, V1...V28, Amount` (the dataset's own format). |
| "Not scored" rows | Those rows had blank or non-numeric values. Fix them in the file. |

## Method

Random Forest, `class_weight="balanced_subsample"` for imbalance, stratified 60/20/20 split,
decision threshold tuned for F1 on the validation set, metrics reported on the untouched test set
(precision, recall, F1, PR-AUC). Accuracy is deliberately not used.

Note: the dataset is anonymised PCA features from 2013 European card transactions; the model is a
learning project, not a production fraud system. Dataset licence: see the Kaggle page.
