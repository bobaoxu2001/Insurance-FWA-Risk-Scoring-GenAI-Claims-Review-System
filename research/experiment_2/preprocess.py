"""Train-only median imputation and mean/std scaling."""

from __future__ import annotations

import numpy as np
import pandas as pd


class TrainOnlyPreprocessor:
    """Median impute then standardize. Statistics from training rows only."""

    def __init__(self, columns: list[str]):
        self.columns = list(columns)
        self.medians_: dict[str, float] | None = None
        self.means_: dict[str, float] | None = None
        self.stds_: dict[str, float] | None = None
        self.n_train_: int | None = None

    def fit(self, frame: pd.DataFrame) -> "TrainOnlyPreprocessor":
        self.medians_ = {}
        self.means_ = {}
        self.stds_ = {}
        self.n_train_ = int(len(frame))
        for col in self.columns:
            s = pd.to_numeric(frame[col], errors="coerce")
            med = float(s.median()) if s.notna().any() else 0.0
            if not np.isfinite(med):
                med = 0.0
            filled = s.fillna(med)
            mean = float(filled.mean())
            std = float(filled.std(ddof=0))
            if not np.isfinite(std) or std == 0.0:
                std = 1.0
            self.medians_[col] = med
            self.means_[col] = mean
            self.stds_[col] = std
        return self

    def transform(self, frame: pd.DataFrame, scale: bool = True) -> np.ndarray:
        if self.medians_ is None:
            raise RuntimeError("preprocessor not fit")
        cols = []
        for col in self.columns:
            s = pd.to_numeric(frame[col], errors="coerce").fillna(self.medians_[col])
            arr = s.to_numpy(dtype=np.float64)
            if scale:
                arr = (arr - self.means_[col]) / self.stds_[col]
            cols.append(arr)
        return np.column_stack(cols) if cols else np.zeros((len(frame), 0))

    def transform_frame(self, frame: pd.DataFrame, scale: bool = True) -> pd.DataFrame:
        arr = self.transform(frame, scale=scale)
        return pd.DataFrame(arr, index=frame.index, columns=self.columns)

    def state_dict(self) -> dict:
        return {
            "columns": self.columns,
            "medians": self.medians_,
            "means": self.means_,
            "stds": self.stds_,
            "n_train": self.n_train_,
        }
