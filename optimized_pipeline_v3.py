import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from scipy.stats import entropy as scipy_entropy
import xgboost as xgb
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings("ignore")

# =========================================================
# TERRACLIMATE SETUP
# TerraClimate provides global monthly climate rasters.
# Variables: tmax, tmin, ppt (precip), soil, srad, vap, ws, aet, pet
#
# HOW TO DOWNLOAD (run once before this script):
#   pip install xarray rioxarray requests
#
#   import requests, os
#   BASE = "https://climate.northwestknowledge.net/TERRACLIMATE-DATA/"
#   YEAR = 2018  # pick a representative year
#   VARS = ["tmax", "tmin", "ppt", "soil", "srad", "vap"]
#   for v in VARS:
#       fname = f"TerraClimate_{v}_{YEAR}.nc"
#       if not os.path.exists(fname):
#           r = requests.get(BASE + fname, stream=True)
#           with open(fname, "wb") as f:
#               for chunk in r.iter_content(1024*1024): f.write(chunk)
#           print(f"Downloaded {fname}")
#
# If you cannot download, set USE_TERRACLIMATE = False below
# and the pipeline will still run with all other features.
# =========================================================

USE_TERRACLIMATE = True   # ← set False if no internet / no rasters

TERRA_VARS  = ["tmax", "tmin", "ppt", "soil", "srad", "vap"]
TERRA_YEAR  = 2018
WINDOW_SIZE = 5   # extract NxN raster window around each point


def extract_terraclimate_features(df, vars_list, year, window=5):
    """
    For each point in df, extract mean/std/min/max from a window×window
    raster neighbourhood for each TerraClimate variable (annual mean).
    Returns a DataFrame of climate features aligned to df index.
    """
    try:
        import xarray as xr
        import rioxarray  # noqa — needed for .rio accessor
    except ImportError:
        print("  xarray/rioxarray not installed — skipping TerraClimate")
        return pd.DataFrame(index=df.index)

    half = window // 2
    records = {i: {} for i in df.index}

    for var in vars_list:
        fname = f"TerraClimate_{var}_{year}.nc"
        try:
            ds  = xr.open_dataset(fname, engine="netcdf4")
            # Annual mean across months
            da  = ds[var].mean(dim="time")

            lats = df["Latitude"].values
            lons = df["Longitude"].values

            for idx, (lat, lon) in zip(df.index, zip(lats, lons)):
                # Select bounding box for window
                lat_step = float(abs(da.lat.diff("lat").mean()))
                lon_step = float(abs(da.lon.diff("lon").mean()))

                lat_min = lat - half * lat_step
                lat_max = lat + half * lat_step
                lon_min = lon - half * lon_step
                lon_max = lon + half * lon_step

                window_da = da.sel(
                    lat=slice(lat_max, lat_min),
                    lon=slice(lon_min, lon_max)
                )
                vals = window_da.values.flatten()
                vals = vals[~np.isnan(vals)]

                if len(vals) == 0:
                    # Fallback: nearest single pixel
                    val = float(da.sel(lat=lat, lon=lon, method="nearest").values)
                    vals = np.array([val])

                records[idx][f"{var}_mean"] = vals.mean()
                records[idx][f"{var}_std"]  = vals.std() if len(vals) > 1 else 0.0
                records[idx][f"{var}_min"]  = vals.min()
                records[idx][f"{var}_max"]  = vals.max()

            ds.close()
            print(f"    ✓ {var}")

        except FileNotFoundError:
            print(f"    ✗ {fname} not found — skipping {var}")
            continue

    return pd.DataFrame.from_dict(records, orient="index")


# =========================================================
# LOAD DATA
# =========================================================

train = pd.read_csv("Training_Data.csv")
test  = pd.read_csv("Test.csv")

print(f"Train: {train.shape} | Test: {test.shape}")
print(f"Class balance: {train['Occurrence Status'].mean():.3f}")


# =========================================================
# SPATIAL BLOCK CV  (increased separation: 8×N_FOLDS clusters)
# =========================================================

N_FOLDS    = 5
N_CLUSTERS = N_FOLDS * 8   # ↑ from 10 → wider geographic separation

coords_train = train[["Latitude", "Longitude"]].values
coords_test  = test[["Latitude",  "Longitude"]].values

km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
train["spatial_block"] = km.fit_predict(coords_train)
block_to_fold          = {b: b % N_FOLDS for b in range(N_CLUSTERS)}
train["spatial_fold"]  = train["spatial_block"].map(block_to_fold)

print("\nSpatial fold distribution:")
print(train.groupby("spatial_fold")["Occurrence Status"].agg(["count", "mean"]))

# Center of dataset (for radial distance feature)
CENTER_LAT = coords_train[:, 0].mean()
CENTER_LON = coords_train[:, 1].mean()


# =========================================================
# GEOMETRY FEATURE ENGINEERING
# =========================================================

def add_geo_features(df):
    df = df.copy()

    lat_r = np.radians(df["Latitude"])
    lon_r = np.radians(df["Longitude"])

    df["lat_sin"] = np.sin(lat_r)
    df["lat_cos"] = np.cos(lat_r)
    df["lon_sin"] = np.sin(lon_r)
    df["lon_cos"] = np.cos(lon_r)

    # Cross interactions
    df["sinlat_coslon"] = np.sin(lat_r) * np.cos(lon_r)   # ← new
    df["coslat_sinlon"] = np.cos(lat_r) * np.sin(lon_r)   # ← new

    # Polynomial
    df["lat_lon"]  = df["Latitude"]  * df["Longitude"]
    df["lat_sq"]   = df["Latitude"]  ** 2
    df["lon_sq"]   = df["Longitude"] ** 2

    # Radial distance from dataset center  ← new
    df["dist_from_center"] = np.sqrt(
        (df["Latitude"]  - CENTER_LAT) ** 2 +
        (df["Longitude"] - CENTER_LON) ** 2
    )

    return df


train = add_geo_features(train)
test  = add_geo_features(test)


# =========================================================
# SPATIAL LAG FEATURES (fold-aware, extended K set)
# =========================================================

K_VALUES = [3, 5, 10, 20, 30, 50, 75]   # ← extended from review

def _compute_lags(query_coords, ref_coords, ref_labels, k):
    k_eff = min(k, len(ref_coords))
    nbrs  = NearestNeighbors(n_neighbors=k_eff).fit(ref_coords)
    dist, idx = nbrs.kneighbors(query_coords)

    means, wts, stds, meds, entrs = [], [], [], [], []
    for i in range(len(query_coords)):
        d    = dist[i] + 1e-9
        w    = 1.0 / d
        vals = ref_labels[idx[i]]

        means.append(vals.mean())
        wts.append(np.sum(w * vals) / np.sum(w))
        stds.append(vals.std())
        meds.append(np.median(vals))                    # ← new

        # Entropy of neighbour labels (diversity signal)  ← new
        p1   = vals.mean()
        p0   = 1 - p1
        p    = np.array([p0, p1])
        p    = p[p > 0]
        entrs.append(float(scipy_entropy(p)))

    return (np.array(means), np.array(wts), np.array(stds),
            np.array(meds), np.array(entrs))


y_arr = train["Occurrence Status"].values

# Initialise lag columns
lag_col_names = []
for k in K_VALUES:
    for stat in ["mean", "wt", "std", "med", "ent"]:
        lag_col_names.append(f"lag_{stat}_{k}")
        train[f"lag_{stat}_{k}"] = np.nan

print("\nComputing spatial lags (train, fold-aware)...")
for fold in range(N_FOLDS):
    val_mask    = train["spatial_fold"].values == fold
    trn_mask    = ~val_mask
    val_coords  = coords_train[val_mask]
    trn_coords  = coords_train[trn_mask]
    trn_labels  = y_arr[trn_mask]
    val_indices = np.where(val_mask)[0]

    for k in K_VALUES:
        mn, wt, sd, md, en = _compute_lags(val_coords, trn_coords, trn_labels, k)
        train.loc[val_indices, f"lag_mean_{k}"] = mn
        train.loc[val_indices, f"lag_wt_{k}"]   = wt
        train.loc[val_indices, f"lag_std_{k}"]  = sd
        train.loc[val_indices, f"lag_med_{k}"]  = md
        train.loc[val_indices, f"lag_ent_{k}"]  = en

print("Computing spatial lags (test)...")
for k in K_VALUES:
    mn, wt, sd, md, en = _compute_lags(coords_test, coords_train, y_arr, k)
    test[f"lag_mean_{k}"] = mn
    test[f"lag_wt_{k}"]   = wt
    test[f"lag_std_{k}"]  = sd
    test[f"lag_med_{k}"]  = md
    test[f"lag_ent_{k}"]  = en


# =========================================================
# DISTANCE-TO-CLASS FEATURES (fold-aware, extended)
# =========================================================

print("Computing distance-to-class features...")

dist_cols = ["dist_pos_mean","dist_pos_min","dist_pos_std",
             "dist_neg_mean","dist_neg_min","dist_neg_std",
             "dist_ratio","dist_diff"]
for col in dist_cols:
    train[col] = np.nan

def _dist_to_class(query, ref, k=5):
    k_eff = min(k, len(ref))
    nbrs  = NearestNeighbors(n_neighbors=k_eff).fit(ref)
    d, _  = nbrs.kneighbors(query)
    return d.mean(axis=1), d.min(axis=1), d.std(axis=1)

for fold in range(N_FOLDS):
    val_mask    = train["spatial_fold"].values == fold
    trn_mask    = ~val_mask
    trn_labels  = y_arr[trn_mask]
    val_c       = coords_train[val_mask]
    trn_c       = coords_train[trn_mask]
    val_indices = np.where(val_mask)[0]

    pos_c = trn_c[trn_labels == 1]
    neg_c = trn_c[trn_labels == 0]

    if len(pos_c) > 0:
        pm, pmi, ps = _dist_to_class(val_c, pos_c)
        train.loc[val_indices, "dist_pos_mean"] = pm
        train.loc[val_indices, "dist_pos_min"]  = pmi
        train.loc[val_indices, "dist_pos_std"]  = ps   # ← new

    if len(neg_c) > 0:
        nm, nmi, ns = _dist_to_class(val_c, neg_c)
        train.loc[val_indices, "dist_neg_mean"] = nm
        train.loc[val_indices, "dist_neg_min"]  = nmi
        train.loc[val_indices, "dist_neg_std"]  = ns   # ← new

    train.loc[val_indices, "dist_ratio"] = (
        train.loc[val_indices, "dist_pos_mean"] /
        (train.loc[val_indices, "dist_neg_mean"] + 1e-9)
    )
    train.loc[val_indices, "dist_diff"] = (          # ← new
        train.loc[val_indices, "dist_neg_min"] -
        train.loc[val_indices, "dist_pos_min"]
    )

# Test
pos_all = coords_train[y_arr == 1]
neg_all = coords_train[y_arr == 0]

pm, pmi, ps = _dist_to_class(coords_test, pos_all)
nm, nmi, ns = _dist_to_class(coords_test, neg_all)
test["dist_pos_mean"] = pm;  test["dist_pos_min"] = pmi;  test["dist_pos_std"] = ps
test["dist_neg_mean"] = nm;  test["dist_neg_min"] = nmi;  test["dist_neg_std"] = ns
test["dist_ratio"]    = pm / (nm + 1e-9)
test["dist_diff"]     = nmi - pmi


# =========================================================
# DENSITY FEATURES (fold-aware, extended radii)
# =========================================================

print("Computing density features...")
RADII = [0.05, 0.1, 0.2, 0.4]   # extended set from review

for radius in RADII:
    for s in ["total","pos","rate"]:
        train[f"density_{s}_{radius}"] = np.nan

for fold in range(N_FOLDS):
    val_mask    = train["spatial_fold"].values == fold
    trn_mask    = ~val_mask
    trn_labels  = y_arr[trn_mask]
    val_c       = coords_train[val_mask]
    trn_c       = coords_train[trn_mask]
    val_indices = np.where(val_mask)[0]

    for radius in RADII:
        nbrs = NearestNeighbors(radius=radius).fit(trn_c)
        res  = nbrs.radius_neighbors(val_c, return_distance=False)
        tot  = np.array([len(x) for x in res])
        pos  = np.array([trn_labels[x].sum() for x in res])
        train.loc[val_indices, f"density_total_{radius}"] = tot
        train.loc[val_indices, f"density_pos_{radius}"]   = pos
        train.loc[val_indices, f"density_rate_{radius}"]  = pos / (tot + 1e-9)

for radius in RADII:
    nbrs = NearestNeighbors(radius=radius).fit(coords_train)
    res  = nbrs.radius_neighbors(coords_test, return_distance=False)
    tot  = np.array([len(x) for x in res])
    pos  = np.array([y_arr[x].sum() for x in res])
    test[f"density_total_{radius}"] = tot
    test[f"density_pos_{radius}"]   = pos
    test[f"density_rate_{radius}"]  = pos / (tot + 1e-9)


# =========================================================
# GRID TARGET ENCODING (fold-aware, 4 scales + count feature)
# =========================================================

print("Computing grid target encoding...")
GRID_SCALES = [5, 10, 20, 40]   # ← extended set from review

for scale in GRID_SCALES:
    train[f"lat_grid_{scale}"] = (train["Latitude"]  * scale).astype(int)
    train[f"lon_grid_{scale}"] = (train["Longitude"] * scale).astype(int)
    train[f"cell_{scale}"]     = (train[f"lat_grid_{scale}"].astype(str)
                                  + "_" + train[f"lon_grid_{scale}"].astype(str))
    test[f"lat_grid_{scale}"]  = (test["Latitude"]   * scale).astype(int)
    test[f"lon_grid_{scale}"]  = (test["Longitude"]  * scale).astype(int)
    test[f"cell_{scale}"]      = (test[f"lat_grid_{scale}"].astype(str)
                                  + "_" + test[f"lon_grid_{scale}"].astype(str))

    for feat in [f"cell_{scale}_rate", f"cell_{scale}_cnt"]:
        train[feat] = np.nan

    for fold in range(N_FOLDS):
        val_mask    = train["spatial_fold"].values == fold
        trn_mask    = ~val_mask
        trn_df      = train[trn_mask]
        val_indices = np.where(val_mask)[0]
        global_mean = trn_df["Occurrence Status"].mean()

        stats = trn_df.groupby(f"cell_{scale}")["Occurrence Status"].agg(["mean","count"])
        rates = stats["mean"];  counts = stats["count"]

        train.loc[val_indices, f"cell_{scale}_rate"] = (
            train.loc[val_indices, f"cell_{scale}"].map(rates).fillna(global_mean).values
        )
        train.loc[val_indices, f"cell_{scale}_cnt"]  = (
            train.loc[val_indices, f"cell_{scale}"].map(counts).fillna(0).values
        )

    # Test
    stats_full  = train.groupby(f"cell_{scale}")["Occurrence Status"].agg(["mean","count"])
    test[f"cell_{scale}_rate"] = (test[f"cell_{scale}"]
                                   .map(stats_full["mean"]).fillna(y_arr.mean()))
    test[f"cell_{scale}_cnt"]  = (test[f"cell_{scale}"]
                                   .map(stats_full["count"]).fillna(0))


# =========================================================
# TERRACLIMATE FEATURES
# =========================================================

if USE_TERRACLIMATE:
    print("\nExtracting TerraClimate features...")
    print("  Train points:")
    terra_train = extract_terraclimate_features(train, TERRA_VARS, TERRA_YEAR, WINDOW_SIZE)
    print("  Test points:")
    terra_test  = extract_terraclimate_features(test,  TERRA_VARS, TERRA_YEAR, WINDOW_SIZE)

    if not terra_train.empty:
        train = pd.concat([train.reset_index(drop=True),
                           terra_train.reset_index(drop=True)], axis=1)
        test  = pd.concat([test.reset_index(drop=True),
                           terra_test.reset_index(drop=True)],  axis=1)
        print(f"  Added {terra_train.shape[1]} climate features")
    else:
        print("  No climate features extracted — continuing without them")


# =========================================================
# FINAL FEATURE SET
# =========================================================

cell_drop    = [f"cell_{s}" for s in GRID_SCALES]
grid_drop    = ([f"lat_grid_{s}" for s in GRID_SCALES]
                + [f"lon_grid_{s}" for s in GRID_SCALES])
meta_drop    = ["ID","Latitude","Longitude","Occurrence Status",
                "spatial_block","spatial_fold"]
drop_cols    = meta_drop + cell_drop + grid_drop

features = [c for c in train.columns if c not in drop_cols]
print(f"\nTotal features: {len(features)}")

X      = np.nan_to_num(train[features].values, nan=0.0)
y      = y_arr
X_test = np.nan_to_num(test[features].values,  nan=0.0)

spatial_folds = train["spatial_fold"].values


# =========================================================
# STACKED ENSEMBLE WITH SPATIAL FOLDS
# Diversified seeds & hyperparameters across models
# =========================================================

oof_xgb  = np.zeros(len(X));  test_xgb = np.zeros(len(X_test))
oof_lgb  = np.zeros(len(X));  test_lgb = np.zeros(len(X_test))
oof_cat  = np.zeros(len(X));  test_cat = np.zeros(len(X_test))

print("\nTraining ensemble with spatial CV...\n")

for fold in range(N_FOLDS):
    val_mask = spatial_folds == fold
    trn_mask = ~val_mask
    X_tr, y_tr   = X[trn_mask], y[trn_mask]
    X_val, y_val = X[val_mask], y[val_mask]
    scale_pos    = (y_tr == 0).sum() / max((y_tr == 1).sum(), 1)

    print(f"Fold {fold+1}: train={trn_mask.sum()} | val={val_mask.sum()} "
          f"| pos_rate={y_val.mean():.3f}")

    # XGBoost — seed 42
    xgb_m = xgb.XGBClassifier(
        n_estimators=2000, max_depth=6, learning_rate=0.02,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        gamma=0.1, reg_alpha=0.1, reg_lambda=2.0,
        scale_pos_weight=scale_pos, tree_method="hist",
        eval_metric="logloss", early_stopping_rounds=50,
        random_state=42, verbosity=0
    )
    xgb_m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    oof_xgb[val_mask] = xgb_m.predict_proba(X_val)[:, 1]
    test_xgb         += xgb_m.predict_proba(X_test)[:, 1] / N_FOLDS

    # LightGBM — seed 123, deeper trees
    lgb_m = LGBMClassifier(
        n_estimators=2000, learning_rate=0.02, num_leaves=127,
        max_depth=10, subsample=0.75, colsample_bytree=0.75,
        min_child_samples=15, reg_alpha=0.05, reg_lambda=1.5,
        scale_pos_weight=scale_pos, random_state=123, verbose=-1
    )
    lgb_m.fit(X_tr, y_tr, eval_set=[(X_val, y_val)],
              callbacks=[
                  __import__("lightgbm").early_stopping(50, verbose=False),
                  __import__("lightgbm").log_evaluation(period=-1)
              ])
    oof_lgb[val_mask] = lgb_m.predict_proba(X_val)[:, 1]
    test_lgb         += lgb_m.predict_proba(X_test)[:, 1] / N_FOLDS

    # CatBoost — seed 7, shallower (more regularized)
    cat_m = CatBoostClassifier(
        iterations=1500, learning_rate=0.02, depth=5,
        l2_leaf_reg=7, scale_pos_weight=scale_pos,
        random_seed=7, verbose=0, early_stopping_rounds=50,
        eval_metric="F1"
    )
    cat_m.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
    oof_cat[val_mask] = cat_m.predict_proba(X_val)[:, 1]
    test_cat         += cat_m.predict_proba(X_test)[:, 1] / N_FOLDS

    # Per-fold diagnostics
    for name, oof_p in [("XGB",oof_xgb),("LGB",oof_lgb),("CAT",oof_cat)]:
        p = oof_p[val_mask]
        best = max(f1_score(y_val,(p>=t).astype(int)) for t in np.linspace(0.1,0.9,100))
        print(f"  {name}: best F1={best:.4f}")
    print()


# =========================================================
# META-LEARNER
# =========================================================

oof_stack  = np.column_stack([oof_xgb, oof_lgb, oof_cat])
test_stack = np.column_stack([test_xgb, test_lgb, test_cat])

meta = LogisticRegression(C=0.5, max_iter=1000, random_state=42)
meta.fit(oof_stack, y)
print(f"Meta weights — XGB:{meta.coef_[0][0]:.3f} | "
      f"LGB:{meta.coef_[0][1]:.3f} | CAT:{meta.coef_[0][2]:.3f}")

oof_meta   = meta.predict_proba(oof_stack)[:, 1]
test_probs = meta.predict_proba(test_stack)[:, 1]


# =========================================================
# THRESHOLD OPTIMISATION
# =========================================================

best_f1, best_t = 0.0, 0.5
for t in np.linspace(0.05, 0.95, 400):
    score = f1_score(y, (oof_meta >= t).astype(int))
    if score > best_f1:
        best_f1, best_t = score, t

print(f"\n{'='*45}")
print(f"  OOF F1 (ensemble) : {best_f1:.5f}")
print(f"  Best threshold     : {best_t:.4f}")
print(f"{'='*45}")

for name, p in [("XGB",oof_xgb),("LGB",oof_lgb),("CAT",oof_cat)]:
    bf = max(f1_score(y,(p>=t).astype(int)) for t in np.linspace(0.05,0.95,200))
    print(f"  {name} best OOF F1: {bf:.5f}")


# =========================================================
# SUBMISSION
# =========================================================

final_pred = (test_probs >= best_t).astype(int)
print(f"\nTest positive rate: {final_pred.mean():.3f}")

submission = pd.DataFrame({"ID": test["ID"], "Target": final_pred})
submission.to_csv("submission_v7_final.csv", index=False)
print("Saved: submission_v7_final.csv")
