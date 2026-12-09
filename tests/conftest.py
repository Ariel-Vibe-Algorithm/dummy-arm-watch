"""What the tests share: the clean data, the M3 model, and what scripts/train_m3.py and scripts/analyze_m3.py wrote.

Run from the repo root:  pip install -r requirements.txt -r requirements-dev.txt  and then  pytest
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # features.py and app.py are in the repo root

from features import JOINTS  # noqa: E402


@pytest.fixture(scope="session")
def clean() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "dummy_arm_clean.parquet")


@pytest.fixture(scope="session")
def rest(clean) -> list:
    """The pose the other joints keep in a planned move, as in the app: the median command of each joint."""
    return clean[[f"{j}_cmd" for j in JOINTS]].median().to_numpy()


@pytest.fixture(scope="session")
def model():
    return joblib.load(ROOT / "models" / "shoulder_lift_m3.joblib")


@pytest.fixture(scope="session")
def band() -> dict:
    return json.loads((ROOT / "models" / "shoulder_lift_m3_band.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def info() -> dict:
    return json.loads((ROOT / "models" / "m3_model_info.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def analysis() -> dict:
    return json.loads((ROOT / "models" / "m3_analysis.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def comparison() -> pd.DataFrame:
    return pd.read_csv(ROOT / "models" / "m3_comparison.csv", index_col="key")


@pytest.fixture(scope="session")
def predictions() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data" / "m3_predictions.parquet")
