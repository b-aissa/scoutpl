"""Functions used by the models (04) and errors (05) notebooks"""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

FEATURES = [
    "goals_scored_90", "assists_90", "influence_90", "creativity_90", "threat_90",
    "bps_90", "clean_sheets_90", "goals_conceded_90", "saves_90",
    "minutes", "matches", "age", "age2", "position",
]


# we learn on the past seasons and check on the future ones
def split_seasons(features):
    train = features[features["season"].isin(["2021-22", "2022-23", "2023-24"])]
    valid = features[features["season"] == "2024-25"]
    test = features[features["season"] == "2025-26"]
    return train, valid, test


# position is a text so we replace it with a 0/1 column per position
def make_X(df, cols):
    return pd.get_dummies(df[cols], columns=["position"], dtype=float)


# same scale for every column, then the ridge (alpha found in 04)
def fit_ridge(df, cols):
    model = make_pipeline(StandardScaler(), Ridge(alpha=0.001))
    model.fit(make_X(df, cols), df["log_value"])
    return model


def fit_xgb(train, valid, cols):
    model = XGBRegressor(
        n_estimators=2000,
        max_depth=3,               # small trees so it doesn't learn the training set by heart
        learning_rate=0.05,        # each tree only fixes a bit of the error
        early_stopping_rounds=50,  # stop when the validation MAE hasn't improved for 50 trees
        eval_metric="mae",
        random_state=42,
    )
    model.fit(make_X(train, cols), train["log_value"],
              eval_set=[(make_X(valid, cols), valid["log_value"])], verbose=False)
    return model


# how much too low the model was on one season, trained on the seasons before it
def level_coef(df, cols, season):
    past = df[df["season"] < season]
    last_season = df[df["season"] == season]
    pred = np.exp(fit_ridge(past, cols).predict(make_X(last_season, cols)))
    return np.exp(last_season["log_value"]).sum() / pred.sum()
