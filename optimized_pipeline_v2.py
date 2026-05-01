import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings("ignore")

# =========================================================
# LOAD DATA
# =========================================================

train = pd.read_csv("Training_Data.csv")
test  = pd.read_csv("Test.csv")

print(f"Train shape: {train.shape}, Test shape: {test.shape}")
print(f"Class balance: {train['Occurrence Status'].mean():.3f}")


# =========================================================
# SPATIAL BLOCK CROSS-VALIDATION
# Creates geographic folds so nearby points are ALWAYS
# in the same fold — this is the correct way to validate
# spatial models and reveals true generalization ability.
# =========================================================

N_FOLDS   = 5
N_CLUSTERS = N_FOLDS * 10  # many clusters → assign to nearest fold

coords_train = train[["Latitude", "Longitude"]].values

# Cluster all training points into geographic blocks
km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
train["spatial_block"] = km.fit_predict(coords_train)

# Assign blocks to folds (round-robin, sorted by block id)
block_to_fold = {b: b % N_FOLDS for b in range(N_CLUSTERS)}
train["spatial_fold"] = train["spatial_block"].map(block_to_fold)

print("\nSpatial fold distribution:")
print(train.groupby("spatial_fold")["Occurrence Status"].agg(["count", "mean"]))


# =========================================================
# FEATURE ENGINEERING
# =========================================================

def add_geo_features(df):
    df = df.copy()

    # Correct radians-based trig encoding
    df["lat_sin"] = np.sin(np.radians(df["Latitude"]))
    df["lat_cos"] = np.cos(np.radians(df["Latitude"]))
    df["lon_sin"] = np.sin(np.radians(df["Longitude"]))
    df["lon_cos"] = np.cos(np.radians(df["Longitude"]))

    # Interaction terms
    df["lat_lon"]     = df["Latitude"]  * df["Longitude"]
    df["lat_sq"]      = df["Latitude"]  ** 2
    df["lon_sq"]      = df["Longitude"] ** 2
    df["lat_lon_sin"] = df["lat_sin"]   * df["lon_sin"]
    df["lat_lon_cos"] = df["lat_cos"]   * df["lon_cos"]

    return df


train = add_geo_features(train)
test  = add_geo_features(test)
coords_test = test[["Latitude", "Longitude"]].values


# =========================================================
# SPATIAL LAG — FOLD-AWARE (no leakage)
#
# For each training point, spatial lags are computed using
# ONLY points from OTHER folds. This mirrors real deployment
# where you never know your neighbors' labels.
# =========================================================

K_VALUES = [5, 10, 20, 50]

lag_cols = []
for k in K_VALUES:
    for stat in ["mean", "wt", "std"]:
        lag_cols.append(f"lag_{stat}_{k}")

for col in lag_cols:
    train[col] = np.nan

print("\nComputing fold-aware spatial lags on train...")

y_arr = train["Occurrence Status"].values

for fold in range(N_FOLDS):
    val_mask = train["spatial_fold"].values == fold
    trn_mask = ~val_mask

    val_coords = coords_train[val_mask]
    trn_coords = coords_train[trn_mask]
    trn_labels = y_arr[trn_mask]

    for k in K_VALUES:
        k_eff = min(k, trn_mask.sum())
        nbrs  = NearestNeighbors(n_neighbors=k_eff).fit(trn_coords)
        dist, idx = nbrs.kneighbors(val_coords)

        means, wts, stds = [], [], []
        for i in range(len(val_coords)):
            d    = dist[i] + 1e-9
            w    = 1.0 / d
            vals = trn_labels[idx[i]]
            means.append(vals.mean())
            wts.append(np.sum(w * vals) / np.sum(w))
            stds.append(vals.std())

        val_indices = np.where(val_mask)[0]
        train.loc[val_indices, f"lag_mean_{k}"] = means
        train.loc[val_indices, f"lag_wt_{k}"]   = wts
        train.loc[val_indices, f"lag_std_{k}"]  = stds


# Test lags: use ALL training data (no fold restriction for test)
print("Computing spatial lags on test...")
for k in K_VALUES:
    nbrs = NearestNeighbors(n_neighbors=k).fit(coords_train)
    dist, idx = nbrs.kneighbors(coords_test)
    means, wts, stds = [], [], []
    for i in range(len(coords_test)):
        d    = dist[i] + 1e-9
        w    = 1.0 / d
        vals = y_arr[idx[i]]
        means.append(vals.mean())
        wts.append(np.sum(w * vals) / np.sum(w))
        stds.append(vals.std())
    test[f"lag_mean_{k}"] = means
    test[f"lag_wt_{k}"]   = wts
    test[f"lag_std_{k}"]  = stds


# =========================================================
# DISTANCE TO CLASS FEATURES (fold-aware on train)
# =========================================================

print("Computing distance-to-class features...")

for col in ["dist_pos_mean", "dist_pos_min", "dist_neg_mean", "dist_neg_min", "dist_ratio"]:
    train[col] = np.nan

for fold in range(N_FOLDS):
    val_mask  = train["spatial_fold"].values == fold
    trn_mask  = ~val_mask
    trn_labels = y_arr[trn_mask]

    pos_c = coords_train[trn_mask][trn_labels == 1]
    neg_c = coords_train[trn_mask][trn_labels == 0]
    val_c = coords_train[val_mask]

    for cls_coords, prefix in [(pos_c, "pos"), (neg_c, "neg")]:
        k = min(3, len(cls_coords))
        if k == 0:
            continue
        nbrs = NearestNeighbors(n_neighbors=k).fit(cls_coords)
        d, _  = nbrs.kneighbors(val_c)
        val_indices = np.where(val_mask)[0]
        train.loc[val_indices, f"dist_{prefix}_mean"] = d.mean(axis=1)
        train.loc[val_indices, f"dist_{prefix}_min"]  = d.min(axis=1)

val_indices_all = np.arange(len(train))
train["dist_ratio"] = (
    train["dist_pos_mean"] / (train["dist_neg_mean"] + 1e-9)
)

# Test: use all training data
pos_coords_all = coords_train[y_arr == 1]
neg_coords_all = coords_train[y_arr == 0]

for cls_c, prefix in [(pos_coords_all, "pos"), (neg_coords_all, "neg")]:
    nbrs = NearestNeighbors(n_neighbors=3).fit(cls_c)
    d, _ = nbrs.kneighbors(coords_test)
    test[f"dist_{prefix}_mean"] = d.mean(axis=1)
    test[f"dist_{prefix}_min"]  = d.min(axis=1)
test["dist_ratio"] = test["dist_pos_mean"] / (test["dist_neg_mean"] + 1e-9)


# =========================================================
# DENSITY FEATURES (fold-aware)
# =========================================================

print("Computing density features...")

RADII = [0.1, 0.5, 1.0]

for radius in RADII:
    for suffix in ["total", "pos", "rate"]:
        train[f"density_{suffix}_{radius}"] = np.nan

for fold in range(N_FOLDS):
    val_mask   = train["spatial_fold"].values == fold
    trn_mask   = ~val_mask
    trn_labels = y_arr[trn_mask]
    val_c      = coords_train[val_mask]
    trn_c      = coords_train[trn_mask]
    val_indices = np.where(val_mask)[0]

    for radius in RADII:
        nbrs = NearestNeighbors(radius=radius).fit(trn_c)
        res  = nbrs.radius_neighbors(val_c, return_distance=False)
        tot  = np.array([len(x) for x in res])
        pos  = np.array([trn_labels[x].sum() for x in res])
        train.loc[val_indices, f"density_total_{radius}"] = tot
        train.loc[val_indices, f"density_pos_{radius}"]   = pos
        train.loc[val_indices, f"density_rate_{radius}"]  = pos / (tot + 1e-9)

# Test
for radius in RADII:
    nbrs = NearestNeighbors(radius=radius).fit(coords_train)
    res  = nbrs.radius_neighbors(coords_test, return_distance=False)
    tot  = np.array([len(x) for x in res])
    pos  = np.array([y_arr[x].sum() for x in res])
    test[f"density_total_{radius}"] = tot
    test[f"density_pos_{radius}"]   = pos
    test[f"density_rate_{radius}"]  = pos / (tot + 1e-9)


# =========================================================
# CELL-LEVEL TARGET ENCODING (fold-aware, no leakage)
# =========================================================

print("Computing cell target encoding...")

for scale in [10, 20]:
    train[f"lat_grid_{scale}"] = (train["Latitude"]  * scale).astype(int)
    train[f"lon_grid_{scale}"] = (train["Longitude"] * scale).astype(int)
    train[f"cell_{scale}"]     = (
        train[f"lat_grid_{scale}"].astype(str) + "_" +
        train[f"lon_grid_{scale}"].astype(str)
    )
    test[f"lat_grid_{scale}"]  = (test["Latitude"]   * scale).astype(int)
    test[f"lon_grid_{scale}"]  = (test["Longitude"]  * scale).astype(int)
    test[f"cell_{scale}"]      = (
        test[f"lat_grid_{scale}"].astype(str) + "_" +
        test[f"lon_grid_{scale}"].astype(str)
    )
    train[f"cell_{scale}_rate"] = np.nan

    for fold in range(N_FOLDS):
        val_mask    = train["spatial_fold"].values == fold
        trn_mask    = ~val_mask
        trn_df      = train[trn_mask]
        val_indices = np.where(val_mask)[0]

        cell_rates = trn_df.groupby(f"cell_{scale}")["Occurrence Status"].mean()
        global_mean = trn_df["Occurrence Status"].mean()

        encoded = train.loc[val_indices, f"cell_{scale}"].map(cell_rates).fillna(global_mean)
        train.loc[val_indices, f"cell_{scale}_rate"] = encoded.values

    # Test: use all training
    cell_rates_full = train.groupby(f"cell_{scale}")["Occurrence Status"].mean()
    test[f"cell_{scale}_rate"] = test[f"cell_{scale}"].map(cell_rates_full).fillna(y_arr.mean())


# =========================================================
# FINAL FEATURE SET
# =========================================================

drop_cols = (
    ["ID", "Latitude", "Longitude", "Occurrence Status",
     "spatial_block", "spatial_fold"]
    + [f"cell_{s}" for s in [10, 20]]
    + [f"lat_grid_{s}" for s in [10, 20]]
    + [f"lon_grid_{s}" for s in [10, 20]]
)

features = [c for c in train.columns if c not in drop_cols]
print(f"\nTotal features: {len(features)}")
print(features)

X      = train[features].values
y      = y_arr
X_test = test[features].values

# Sanity check — no more perfect signals
print(f"\nFeature NaN count: {np.isnan(X).sum()}")
X = np.nan_to_num(X, nan=0.0)
X_test = np.nan_to_num(X_test, nan=0.0)


# =========================================================
# TRAIN MODELS WITH SPATIAL CV FOLDS
# =========================================================

spatial_folds = train["spatial_fold"].values

oof_xgb  = np.zeros(len(X))
oof_lgb  = np.zeros(len(X))
oof_cat  = np.zeros(len(X))
test_xgb = np.zeros(len(X_test))
test_lgb = np.zeros(len(X_test))
test_cat = np.zeros(len(X_test))

print("\nTraining with spatial CV folds...")

for fold in range(N_FOLDS):
    val_mask  = spatial_folds == fold
    trn_mask  = ~val_mask

    X_tr, y_tr = X[trn_mask], y[trn_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    scale_pos = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

    print(f"\n  Fold {fold+1}: train={trn_mask.sum()}, val={val_mask.sum()}, "
          f"val_pos_rate={y_val.mean():.3f}")

    # --- XGBoost ---
    xgb_m = xgb.XGBClassifier(
        n_estimators=2000,
        max_depth=6,
        learning_rate=0.02,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        gamma=0.1,
        reg_alpha=0.1,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos,
        tree_method="hist",
        eval_metric="logloss",
        early_stopping_rounds=50,
        random_state=42,
        verbosity=0
    )
    xgb_m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_mask]  = xgb_m.predict_proba(X_val)[:, 1]
    test_xgb          += xgb_m.predict_proba(X_test)[:, 1] / N_FOLDS

    # --- LightGBM ---
    lgb_m = LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.02,
        num_leaves=63,
        max_depth=8,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos,
        random_state=42,
        verbose=-1
    )
    lgb_m.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        callbacks=[
            __import__("lightgbm").early_stopping(50, verbose=False),
            __import__("lightgbm").log_evaluation(period=-1)
        ]
    )
    oof_lgb[val_mask]  = lgb_m.predict_proba(X_val)[:, 1]
    test_lgb          += lgb_m.predict_proba(X_test)[:, 1] / N_FOLDS

    # --- CatBoost ---
    cat_m = CatBoostClassifier(
        iterations=1500,
        learning_rate=0.02,
        depth=6,
        l2_leaf_reg=5,
        scale_pos_weight=scale_pos,
        random_seed=42,
        verbose=0,
        early_stopping_rounds=50,
        eval_metric="F1"
    )
    cat_m.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
    oof_cat[val_mask]  = cat_m.predict_proba(X_val)[:, 1]
    test_cat          += cat_m.predict_proba(X_test)[:, 1] / N_FOLDS

    # Per-fold F1 (at 0.5 threshold — just for monitoring)
    fold_f1_xgb = f1_score(y_val, (oof_xgb[val_mask] >= 0.5).astype(int))
    fold_f1_lgb = f1_score(y_val, (oof_lgb[val_mask] >= 0.5).astype(int))
    fold_f1_cat = f1_score(y_val, (oof_cat[val_mask] >= 0.5).astype(int))
    print(f"    Fold F1 @ 0.5 → XGB: {fold_f1_xgb:.4f} | LGB: {fold_f1_lgb:.4f} | CAT: {fold_f1_cat:.4f}")


# =========================================================
# META-LEARNER
# =========================================================

oof_stack  = np.column_stack([oof_xgb, oof_lgb, oof_cat])
test_stack = np.column_stack([test_xgb, test_lgb, test_cat])

meta = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
meta.fit(oof_stack, y)
print(f"\nMeta weights — XGB: {meta.coef_[0][0]:.3f} | "
      f"LGB: {meta.coef_[0][1]:.3f} | CAT: {meta.coef_[0][2]:.3f}")

oof_meta   = meta.predict_proba(oof_stack)[:, 1]
test_probs = meta.predict_proba(test_stack)[:, 1]


# =========================================================
# THRESHOLD OPTIMIZATION
# =========================================================

best_f1, best_t = 0.0, 0.5
for t in np.linspace(0.05, 0.95, 400):
    preds = (oof_meta >= t).astype(int)
    score = f1_score(y, preds)
    if score > best_f1:
        best_f1, best_t = score, t

print(f"\n{'='*45}")
print(f"  OOF F1 Score  : {best_f1:.5f}")
print(f"  Best Threshold: {best_t:.4f}")
print(f"{'='*45}")

# Per-model OOF
for name, p in [("XGB", oof_xgb), ("LGB", oof_lgb), ("CAT", oof_cat)]:
    bf = max(f1_score(y, (p >= t).astype(int)) for t in np.linspace(0.05, 0.95, 200))
    print(f"  {name} best OOF F1: {bf:.5f}")


# =========================================================
# SUBMISSION
# =========================================================

final_pred = (test_probs >= best_t).astype(int)
print(f"\nTest positive rate: {final_pred.mean():.3f}")

submission = pd.DataFrame({"ID": test["ID"], "Target": final_pred})
submission.to_csv("submission_v6_spatial_cv.csv", index=False)
print("Saved: submission_v6_spatial_cv.csv")
