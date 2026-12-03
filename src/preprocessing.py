"""Leakage-free preprocessing pipeline for the DrivenData Pump It Up dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

# Excluded from modeling features:
# - id: row identifier
# - recorded_by: single constant value across all rows
# - num_private: 98.7% zeros, undocumented
# - wpt_name: 37k+ near-unique arbitrary waterpoint names
# - scheme_name: 47.4% missing noisy text (scheme_management retained)
# - quantity_group, payment: exact 1-to-1 duplicates of quantity and payment_type
# - extraction_type_group, extraction_type_class, management_group, quality_group,
#   source_type, source_class, waterpoint_type_group: coarser duplicates of kept columns
# - region_code: redundant with region + district_code + lga
DROP_COLS = [
    "id",
    "recorded_by",
    "num_private",
    "wpt_name",
    "scheme_name",
    "quantity_group",
    "payment",
    "extraction_type_group",
    "extraction_type_class",
    "management_group",
    "quality_group",
    "source_type",
    "source_class",
    "waterpoint_type_group",
    "region_code",
]

GEO_TEMP_ZERO_COLS = ["longitude", "latitude", "gps_height", "construction_year"]
SKEW_NUM_COLS = ["amount_tsh", "population"]
NUM_COLS = [
    "longitude",
    "latitude",
    "gps_height",
    "construction_year",
    "year_recorded",
    "month_recorded",
    "pump_age",
]
HIGH_CARD_COLS = ["funder", "installer", "ward", "subvillage", "lga"]
LOW_CARD_COLS = [
    "basin",
    "region",
    "district_code",
    "public_meeting",
    "scheme_management",
    "permit",
    "extraction_type",
    "management",
    "payment_type",
    "water_quality",
    "quantity",
    "source",
    "waterpoint_type",
]

_MISSING_TOKENS = {"", "0", "none", "nan", "<na>"}


def safe_log1p(x: np.ndarray) -> np.ndarray:
    """Apply log1p after clamping negatives to zero (top-level for joblib pickling)."""
    # shortcut: log1p + RobustScaler used instead of 1.5*IQR capping because 70.1% zeros give Q3=20 in amount_tsh; revisit if using zero-inflated models
    return np.log1p(np.clip(np.asarray(x, dtype=np.float64), 0.0, None))


class WaterPumpCleaner(BaseEstimator, TransformerMixin):
    """Replace disguised zeros, impute geo/temporal columns by region/district, and engineer date features."""

    def _clean_base(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df.loc[df["longitude"] == 0, "longitude"] = np.nan
        df.loc[df["latitude"] > -0.01, "latitude"] = np.nan
        # shortcut: exact 0 gps_height treated as disguised missing (negative coastal heights kept); add missingness indicator if altitude=0m matters
        df.loc[df["gps_height"] == 0, "gps_height"] = np.nan
        df.loc[df["construction_year"] == 0, "construction_year"] = np.nan

        for col in HIGH_CARD_COLS:
            s = df[col].astype("string").str.strip().str.lower().fillna("missing")
            df[col] = s.where(~s.isin(_MISSING_TOKENS), "missing").astype(object)

        for col in LOW_CARD_COLS:
            s = df[col].astype("string").str.strip().fillna("missing")
            df[col] = s.replace({"": "missing", "<NA>": "missing"}).astype(object)

        return df

    def fit(self, X: pd.DataFrame, y=None):
        df = self._clean_base(X)
        self.reg_dist_medians_ = df.groupby(["region", "district_code"], dropna=False)[
            GEO_TEMP_ZERO_COLS
        ].median()
        self.reg_medians_ = df.groupby("region", dropna=False)[GEO_TEMP_ZERO_COLS].median()
        self.global_medians_ = df[GEO_TEMP_ZERO_COLS].median()

        transformed = self._apply_transform(df)
        self.feature_names_out_ = np.asarray(transformed.columns.tolist(), dtype=object)
        return self

    def _apply_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        reg_dist_idx = pd.MultiIndex.from_frame(df[["region", "district_code"]])
        for col in GEO_TEMP_ZERO_COLS:
            missing = df[col].isna()
            if not missing.any():
                continue
            rd_vals = self.reg_dist_medians_[col].reindex(reg_dist_idx).to_numpy()
            r_vals = self.reg_medians_[col].reindex(df["region"]).to_numpy()
            fill_vals = np.where(np.isnan(rd_vals), r_vals, rd_vals)
            fill_vals = np.where(np.isnan(fill_vals), self.global_medians_[col], fill_vals)
            df.loc[missing, col] = fill_vals[missing]

        rec_dt = pd.to_datetime(df["date_recorded"])
        df["year_recorded"] = rec_dt.dt.year.astype(np.float64)
        df["month_recorded"] = rec_dt.dt.month.astype(np.float64)
        # Clip 9 anomalous rows where construction_year > year_recorded
        df["pump_age"] = np.maximum(0.0, df["year_recorded"] - np.round(df["construction_year"]))

        drop_existing = [c for c in [*DROP_COLS, "date_recorded"] if c in df.columns]
        return df.drop(columns=drop_existing)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return self._apply_transform(self._clean_base(X))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return self.feature_names_out_


class FrequencyEncoder(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Map high-cardinality categories to training-split relative frequencies (unseen -> 0.0)."""

    # shortcut: frequency encoding can collide on rare categories with equal counts; upgrade to out-of-fold target encoding during cross-validation if needed
    def fit(self, X, y=None):
        df = pd.DataFrame(X)
        self.n_features_in_ = df.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.freq_maps_ = [
            df.iloc[:, i].astype(str).value_counts(normalize=True).to_dict()
            for i in range(df.shape[1])
        ]
        return self

    def transform(self, X) -> np.ndarray:
        df = pd.DataFrame(X)
        cols = [
            df.iloc[:, i].astype(str).map(self.freq_maps_[i]).fillna(0.0).to_numpy(dtype=np.float64)
            for i in range(df.shape[1])
        ]
        return np.column_stack(cols)


def build_preprocessing_pipeline() -> Pipeline:
    """Build the end-to-end, leakage-free sklearn preprocessing pipeline."""
    skew_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
            ("scale", RobustScaler()),
        ]
    )
    num_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", RobustScaler()),
        ]
    )
    high_card_pipe = Pipeline(
        [
            ("freq", FrequencyEncoder()),
            ("scale", RobustScaler()),
        ]
    )
    low_card_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    encode_scale = ColumnTransformer(
        transformers=[
            ("skew_num", skew_pipe, SKEW_NUM_COLS),
            ("num", num_pipe, NUM_COLS),
            ("high_card", high_card_pipe, HIGH_CARD_COLS),
            ("low_card", low_card_pipe, LOW_CARD_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        [
            ("clean", WaterPumpCleaner()),
            ("encode_scale", encode_scale),
        ]
    )
