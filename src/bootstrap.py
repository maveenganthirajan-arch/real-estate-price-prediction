"""Self-healing setup so the app works on any host.

If the data, database or trained model is missing, or the saved model was built
with an incompatible scikit-learn version, rebuild everything from the bundled
synthetic generator (takes a few seconds).
"""
from __future__ import annotations

import sklearn

from . import config


def _model_ok() -> bool:
    if not (config.MODEL_PATH.exists() and config.TEST_PRED_PATH.exists()
            and config.CLEAN_CSV.exists() and config.DB_PATH.exists()):
        return False
    try:
        import joblib

        bundle = joblib.load(config.MODEL_PATH)
        saved = bundle.get("versions", {}).get("sklearn")
        return saved == sklearn.__version__
    except Exception:
        return False


def rebuild(n: int = 3000) -> None:
    import pandas as pd

    from . import data_cleaning, db, generate_data, train_model

    generate_data.main(n, config.RANDOM_STATE)
    raw = pd.read_csv(config.RAW_CSV, dtype={"zip_code": str})
    clean, report = data_cleaning.clean_listings(raw)
    data_cleaning.save(clean, report)
    conn = db.connect()
    db.write_clean(clean, conn)
    conn.close()
    train_model.main(data_source="synthetic")


def ensure_ready() -> bool:
    """Return True if a rebuild was needed."""
    if _model_ok():
        return False
    rebuild()
    return True
