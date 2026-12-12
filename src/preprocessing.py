"""Leakage-free preprocessing pipeline for the DrivenData Pump It Up dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTENC
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler
from sklearn.utils.validation import check_is_fitted

# Excluded from modeling features:
# - id: row identifier
# - recorded_by: single constant value across all rows
# - num_private: 98.7% zeros, undocumented
# - wpt_name: 37k+ near-unique arbitrary waterpoint names
# - scheme_name: 48.5% explicit missing noisy text (scheme_management retained)
# - quantity_group, payment: exact 1-to-1 duplicates of quantity and payment_type
# - extraction_type_group, extraction_type_class, management_group, quality_group,
#   source_type, source_class, waterpoint_type_group: coarser duplicates of kept columns
# - region_code: redundant with region + region_district + lga
# - district_code: retained internally for hierarchical (region, district_code) median
#   imputation, then dropped after forming the composite region_district feature
# Retained zero-valued features & binary missingness indicators:
# - amount_tsh, population: zeros retained as values alongside *_is_zero indicators
# - construction_year_missing, gps_height_missing, gps_coord_missing: computed before
#   disguised-zero replacement and hierarchical imputation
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
FLAG_COLS = [
    "amount_tsh_is_zero",
    "population_is_zero",
    "construction_year_missing",
    "gps_height_missing",
    "gps_coord_missing",
]
HIGH_CARD_COLS = ["funder", "installer", "ward", "subvillage", "lga"]
LOW_CARD_COLS = [
    "basin",
    "region",
    "region_district",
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
    # Note: log1p + RobustScaler used instead of 1.5*IQR capping because 70.1% zeros give Q3=20 in amount_tsh.
    return np.log1p(np.clip(np.asarray(x, dtype=np.float64), 0.0, None))


class WaterPumpCleaner(BaseEstimator, TransformerMixin):
    """Replace disguised zeros, impute geo/temporal columns by region/district, and engineer date features."""

    def _clean_base(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        # Compute binary indicator flags BEFORE disguised-zero replacement and imputation
        df["amount_tsh_is_zero"] = (df["amount_tsh"] == 0).astype(np.float64)
        df["population_is_zero"] = (df["population"] == 0).astype(np.float64)
        df["construction_year_missing"] = (
            df["construction_year"].isna() | (df["construction_year"] == 0)
        ).astype(np.float64)
        df["gps_height_missing"] = (
            df["gps_height"].isna() | (df["gps_height"] == 0)
        ).astype(np.float64)
        df["gps_coord_missing"] = (
            df["longitude"].isna()
            | (df["longitude"] == 0)
            | df["latitude"].isna()
            | (df["latitude"] > -0.01)
        ).astype(np.float64)

        df.loc[df["longitude"] == 0, "longitude"] = np.nan
        df.loc[df["latitude"] > -0.01, "latitude"] = np.nan
        # Note: exact 0 gps_height treated as disguised missing (negative coastal heights kept); gps_height_missing flag computed above.
        df.loc[df["gps_height"] == 0, "gps_height"] = np.nan
        df.loc[df["construction_year"] == 0, "construction_year"] = np.nan

        for col in HIGH_CARD_COLS:
            s = df[col].astype("string").str.strip().str.lower().fillna("missing")
            df[col] = s.where(~s.isin(_MISSING_TOKENS), "missing").astype(object)

        dc = (
            pd.to_numeric(df["district_code"], errors="coerce")
            .astype("Int64")
            .astype("string")
            .fillna("missing")
        )
        df["district_code"] = dc.replace({"": "missing", "<NA>": "missing"}).astype(object)

        raw_low_cols = [c for c in LOW_CARD_COLS if c != "region_district"]
        for col in raw_low_cols:
            s = df[col].astype("string").str.strip().fillna("missing")
            df[col] = s.replace({"": "missing", "<NA>": "missing"}).astype(object)

        # Composite region_district feature (district_code kept temporarily for grouped imputation)
        df["region_district"] = (
            df["region"].astype(str) + "_" + df["district_code"].astype(str)
        ).astype(object)

        return df

    def fit(self, X: pd.DataFrame, y=None):
        df = self._clean_base(X)
        self.reg_dist_medians_ = df.groupby(["region", "district_code"], dropna=False)[
            GEO_TEMP_ZERO_COLS
        ].median()
        self.reg_medians_ = df.groupby("region", dropna=False)[GEO_TEMP_ZERO_COLS].median()
        self.global_medians_ = df[GEO_TEMP_ZERO_COLS].median()

        drop_set = {*DROP_COLS, "date_recorded", "district_code"}
        out_cols = [c for c in df.columns if c not in drop_set]
        for eng_col in ("year_recorded", "month_recorded", "pump_age"):
            if eng_col not in out_cols:
                out_cols.append(eng_col)
        self.feature_names_out_ = np.asarray(out_cols, dtype=object)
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

        drop_existing = [c for c in [*DROP_COLS, "date_recorded", "district_code"] if c in df.columns]
        return df.drop(columns=drop_existing)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, ["reg_dist_medians_", "reg_medians_", "global_medians_", "feature_names_out_"])
        return self._apply_transform(self._clean_base(X))

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        check_is_fitted(self, ["reg_dist_medians_", "reg_medians_", "global_medians_", "feature_names_out_"])
        return self.feature_names_out_


class FrequencyEncoder(OneToOneFeatureMixin, BaseEstimator, TransformerMixin):
    """Map high-cardinality categories to training-split relative frequencies (unseen -> 0.0)."""

    # Note: frequency encoding can collide on rare categories with equal counts; out-of-fold target encoding can be evaluated during cross-validation in Assignment II.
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
        check_is_fitted(self, ["freq_maps_", "n_features_in_"])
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
            ("flags", "passthrough", FLAG_COLS),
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


def make_smotenc_train(
    preprocessor: Pipeline,
    X_train: pd.DataFrame,
    y_train: np.ndarray | pd.Series,
    random_state: int = 42,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate a leakage-free SMOTENC-resampled training set using already-fitted transformers.

    Numeric and high-cardinality columns are cleaned, imputed, frequency-encoded (for
    high-cardinality features), and scaled first so SMOTENC treats them as continuous
    features in robust-scaled space, while low-cardinality categoricals and binary flags
    are resampled as discrete strings and then encoded with the already-fitted training
    encoders (no refit).
    """
    clean = preprocessor.named_steps["clean"].transform(X_train)
    ct = preprocessor.named_steps["encode_scale"]

    X_skew = ct.named_transformers_["skew_num"].transform(clean[SKEW_NUM_COLS])
    X_num = ct.named_transformers_["num"].transform(clean[NUM_COLS])
    X_high = ct.named_transformers_["high_card"].transform(clean[HIGH_CARD_COLS])
    X_cont = np.hstack([X_skew, X_num, X_high]).astype(np.float64)
    n_skew = len(SKEW_NUM_COLS)
    n_num = len(NUM_COLS)
    n_cont = X_cont.shape[1]

    cont_cols = [*SKEW_NUM_COLS, *NUM_COLS, *HIGH_CARD_COLS]
    cat_cols = [*LOW_CARD_COLS, *FLAG_COLS]

    X_mix = pd.DataFrame(X_cont, columns=cont_cols, index=clean.index)
    for col in LOW_CARD_COLS:
        X_mix[col] = clean[col].astype(str).astype(object)
    for col in FLAG_COLS:
        X_mix[col] = clean[col].astype(int).astype(str).astype(object)

    cat_indices = list(range(n_cont, n_cont + len(cat_cols)))
    smotenc = SMOTENC(
        categorical_features=cat_indices,
        random_state=random_state,
        k_neighbors=k_neighbors,
    )
    X_res_mix, y_res = smotenc.fit_resample(X_mix, y_train)

    X_res_skew = X_res_mix.iloc[:, :n_skew].to_numpy(dtype=np.float64)
    X_res_num = X_res_mix.iloc[:, n_skew : n_skew + n_num].to_numpy(dtype=np.float64)
    X_res_high = X_res_mix.iloc[:, n_skew + n_num : n_cont].to_numpy(dtype=np.float64)
    X_res_low = ct.named_transformers_["low_card"].transform(X_res_mix[LOW_CARD_COLS])
    X_res_flags = X_res_mix[FLAG_COLS].astype(np.float64).to_numpy()

    # Deterministically recompute zero indicators from resampled continuous values (0.00% mismatch)
    zero_scaled = ct.named_transformers_["skew_num"].transform(
        pd.DataFrame([[0.0, 0.0]], columns=SKEW_NUM_COLS)
    )[0]
    X_res_flags[:, FLAG_COLS.index("amount_tsh_is_zero")] = np.isclose(
        X_res_skew[:, 0], zero_scaled[0], atol=1e-5
    ).astype(np.float64)
    X_res_flags[:, FLAG_COLS.index("population_is_zero")] = np.isclose(
        X_res_skew[:, 1], zero_scaled[1], atol=1e-5
    ).astype(np.float64)

    X_res_arr = np.hstack([X_res_skew, X_res_num, X_res_high, X_res_low, X_res_flags]).astype(
        np.float32
    )
    feature_names = preprocessor.get_feature_names_out()
    X_res_df = pd.DataFrame(X_res_arr, columns=feature_names)
    return X_res_df, np.asarray(y_res)
