import io
import joblib  
import pandas as pd
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error



st.set_page_config(page_title="Electricity Consumption Predictor", layout="wide")

st.title("⚡ Electricity Consumption Predictor")
st.caption("Bring your model or train a quick baseline — then test predictions with custom feature inputs.")

# --- Helpers ---
def infer_columns_from_model(model):
    """
    Try hard to recover original input feature names for UI ordering.
    Works with bare estimators, Pipelines, and ColumnTransformers.
    Returns [] if we can't infer.
    """
    # 1) Direct
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)

    # 2) Pipeline: try final step, else walk steps
    if isinstance(model, Pipeline):
        # last step
        last = model.steps[-1][1]
        if hasattr(last, "feature_names_in_"):
            return list(last.feature_names_in_)
        # look through steps for ColumnTransformer or anything with feature_names_in_
        for _, step in model.steps:
            if hasattr(step, "feature_names_in_"):
                return list(step.feature_names_in_)
            if isinstance(step, ColumnTransformer):
                cols = _columns_from_column_transformer(step)
                if cols:
                    return cols

    # 3) ColumnTransformer directly
    if isinstance(model, ColumnTransformer):
        cols = _columns_from_column_transformer(model)
        if cols:
            return cols

    return []

def _columns_from_column_transformer(ct: ColumnTransformer):
    """
    Attempt to reconstruct the input column order from a ColumnTransformer.
    This is best-effort: assumes most transformers use explicit column lists.
    """
    col_order = []
    for name, trans, cols in ct.transformers_:
        if name == 'remainder' and trans == 'drop':
            continue
        if cols == 'drop':
            continue
        if cols == 'passthrough':
            # if passthrough and ct._feature_names_in is present, append those not already included
            base = getattr(ct, 'feature_names_in_', None)
            if base is not None:
                for c in base:
                    if c not in col_order:
                        col_order.append(c)
            continue
        # explicit list/array of columns
        if isinstance(cols, (list, tuple, np.ndarray)):
            for c in cols:
                if c not in col_order:
                    col_order.append(c)
    return col_order


def ensure_target_meta(default_units="MWh", default_target_names=None):
    """
    Ensure st.session_state.target_meta exists with:
        - 'units': str
        - 'target_names': list[str] (e.g., ["Residential","Commercial","Industrial"])
    Shows a small UI if missing.
    """
    meta = st.session_state.get("target_meta") or {}
    units = meta.get("units", default_units)
    target_names = meta.get("target_names") or default_target_names

    if not target_names:
        with st.expander("Label outputs (only shown once)", expanded=True):
            # sensible default for your case
            preset = st.radio(
                "Preset",
                ["Residential,Commercial,Industrial", "Custom..."],
                index=0, horizontal=True
            )
            if preset.startswith("Residential"):
                tn_val = "Residential,Commercial,Industrial"
            else:
                tn_val = st.text_input(
                    "Comma-separated target names",
                    value="Residential,Commercial,Industrial"
                )
            units = st.text_input("Units", value=units)
            if st.button("Apply labels", key="btn_apply_targets"):
                tnames = [t.strip() for t in tn_val.split(",") if t.strip()]
                if not tnames:
                    st.error("Please enter at least one target name.")
                else:
                    st.session_state.target_meta = {"units": units, "target_names": tnames}
                    st.success(f"Targets: {', '.join(tnames)} • Units: {units}")

    return st.session_state.get("target_meta", {"units": units, "target_names": target_names or []})


import matplotlib.pyplot as plt

def parity_plots_small(y_true_like, y_pred_like, target_names=None, title_prefix="Model"):
    """
    Compact parity plots: one per target, rendered in two columns if >1 target.
    y_true_like: Series/DataFrame/ndarray
    y_pred_like: ndarray shape (n_samples,) or (n_samples, n_targets)
    """
    # coerce y_true to DataFrame + names
    if isinstance(y_true_like, pd.Series):
        tnames = target_names or [y_true_like.name or "target"]
        y_true_df = y_true_like.to_frame(tnames[0])
    elif isinstance(y_true_like, pd.DataFrame):
        y_true_df = y_true_like.copy()
        tnames = target_names or list(y_true_df.columns)
    else:
        arr = np.asarray(y_true_like)
        if arr.ndim == 1:
            arr = arr[:, None]
        tnames = target_names or [f"target_{i+1}" for i in range(arr.shape[1])]
        y_true_df = pd.DataFrame(arr, columns=tnames)

    y_pred = np.asarray(y_pred_like)
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]

    n_t = min(y_pred.shape[1], len(tnames))
    tnames = tnames[:n_t]

    # two-column grid
    cols = st.columns(2) if n_t > 1 else [st]
    for i, tgt in enumerate(tnames):
        with cols[i % 2]:
            y_true_i = pd.to_numeric(y_true_df[tgt], errors="coerce").values
            y_pred_i = y_pred[:, i]

            lo = float(np.nanmin([np.nanmin(y_true_i), np.nanmin(y_pred_i)]))
            hi = float(np.nanmax([np.nanmax(y_true_i), np.nanmax(y_pred_i)]))
            pad = 0.05 * (hi - lo if hi > lo else 1.0)
            lo, hi = lo - pad, hi + pad

            fig, ax = plt.subplots(figsize=(2.8, 2.0), dpi=100)
            ax.scatter(y_true_i, y_pred_i, s=10, alpha=0.7)
            ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="y = x")
            ax.set_xlabel("Actual", fontsize=8)
            ax.set_ylabel("Predicted", fontsize=8)
            ax.set_title(f"{title_prefix}: {tgt}", fontsize=9, pad=3)
            ax.tick_params(labelsize=8)
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7, loc="best")
            fig.tight_layout()
            st.pyplot(fig, clear_figure=True)


def get_target_names_and_units():
    meta = ensure_target_meta(default_units="MWh", default_target_names=["Residential","Commercial","Industrial"])
    tnames = meta.get("target_names") or ["Residential","Commercial","Industrial"]
    units = meta.get("units", "MWh")
    return tnames, units

def ensure_three_outputs(y_pred, label):
    y = np.asarray(y_pred)
    if y.ndim == 1:
        y = y.reshape(1, -1)
    if y.shape[1] != 3:
        st.error(f"{label} produced {y.shape[1]} output(s). Expected 3 to match your labels.")
        st.stop()
    return y


# ======== SIDEBAR: LOAD MODEL OR TRAIN (NORMAL VERSION) ========
# Session defaults
if "model" not in st.session_state:
    st.session_state.model = None
if "feature_cols" not in st.session_state:
    st.session_state.feature_cols = []
if "training_df" not in st.session_state:
    st.session_state.training_df = None
if "target_col" not in st.session_state:
    st.session_state.target_col = None
if "target_meta" not in st.session_state:
    st.session_state.target_meta = {} 

# ======== SIDEBAR: LOAD TWO MODELS (A & B) ========
import io, json, joblib, warnings
from sklearn.exceptions import InconsistentVersionWarning

# --- session defaults ---
for k, v in [
    ("model_A", None),
    ("model_B", None),
    ("features_A", []),
    ("features_B", []),
    ("feature_cols", []),
    ("target_meta", {}),
]:
    if k not in st.session_state:
        st.session_state[k] = v

# --- helpers ---
def unpack_model_obj(obj):
    """Support raw estimator OR {'model': estimator, 'meta': {...}}."""
    if isinstance(obj, dict) and "model" in obj:
        model = obj["model"]
        meta = obj.get("meta", {}) if isinstance(obj.get("meta", {}), dict) else {}
        return model, meta
    return obj, {}

def read_model_from_uploader(file):
    """Read uploaded bytes with joblib and surface version warnings."""
    raw = file.read()
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always", InconsistentVersionWarning)
        obj = joblib.load(io.BytesIO(raw))
    for w in wlist:
        if isinstance(w.message, InconsistentVersionWarning):
            st.warning(str(w.message))
    return obj

def load_slot(slot_key, pkl_file, feat_json):
    """Load model into session_state for slot 'A' or 'B'."""
    try:
        obj = read_model_from_uploader(pkl_file)
        model, meta = unpack_model_obj(obj)

        if not hasattr(model, "predict"):
            st.error(f"Model {slot_key}: uploaded object has no .predict method.")
            return

        # infer features; allow JSON override
        feature_cols = infer_columns_from_model(model)
        if feat_json is not None:
            try:
                feature_cols = json.load(feat_json)
            except Exception as e:
                st.error(f"Model {slot_key}: failed to parse feature JSON: {e}")

        st.session_state[f"model_{slot_key}"]    = model
        st.session_state[f"features_{slot_key}"] = feature_cols or []
        # keep any meta the bundle provided (optional)
        if meta:
            st.session_state["target_meta"] = {**st.session_state.get("target_meta", {}), **meta}

        if feature_cols:
            st.success(f"Model {slot_key}: loaded with {len(feature_cols)} feature(s).")
        else:
            st.info(f"Model {slot_key}: loaded, but feature names not inferred. "
                    f"Upload a JSON list or ensure feature_names_in_ is present.")
    except Exception as e:
        st.error(f"Model {slot_key}: failed to load — {e}")

def reconcile_features(fA, fB):
    """Unify feature order for downstream UI/prediction."""
    fA = fA or []
    fB = fB or []
    if not fA and not fB:
        return []
    if fA == fB:
        return fA
    if fA and fB:
        st.warning("Feature lists differ between Model A and Model B. "
                   "Using Model A’s order and appending B-only columns at the end.")
        merged = fA + [c for c in fB if c not in set(fA)]
        return merged
    return fA if fA else fB


with st.sidebar:
    st.header("Model Sources")
    st.write("Upload two scikit-learn models (.pkl / .joblib). Optionally provide per-model feature list (.json).")

    # --- Model A ---
    with st.expander("Model A", expanded=True):
        pkl_A  = st.file_uploader("Model A (.pkl / .joblib / .sav)", type=["pkl","joblib","sav"], key="uA")
        feat_A = st.file_uploader("Model A features (.json) — optional", type=["json"], key="fA")
        cA1, cA2 = st.columns(2)
        with cA1: load_A = st.button("Load A", key="btn_load_A")
        with cA2: clr_A  = st.button("Clear A", key="btn_clear_A")

        if clr_A:
            for k in ["model_A","features_A"]:
                st.session_state[k] = None if k.startswith("model") else []
            st.success("Cleared Model A.")

        if load_A:
            if pkl_A is None:
                st.warning("Choose a file for Model A.")
            else:
                load_slot("A", pkl_A, feat_A)

    # --- Model B ---
    with st.expander("Model B", expanded=True):
        pkl_B  = st.file_uploader("Model B (.pkl / .joblib / .sav)", type=["pkl","joblib","sav"], key="uB")
        feat_B = st.file_uploader("Model B features (.json) — optional", type=["json"], key="fB")
        cB1, cB2 = st.columns(2)
        with cB1: load_B = st.button("Load B", key="btn_load_B")
        with cB2: clr_B  = st.button("Clear B", key="btn_clear_B")

        if clr_B:
            for k in ["model_B","features_B"]:
                st.session_state[k] = None if k.startswith("model") else []
            st.success("Cleared Model B.")

        if load_B:
            if pkl_B is None:
                st.warning("Choose a file for Model B.")
            else:
                load_slot("B", pkl_B, feat_B)

    # --- Clear both ---
    if st.button("Clear BOTH models", key="btn_clear_both"):
        for k in ["model_A","features_A","model_B","features_B"]:
            st.session_state[k] = None if k.startswith("model") else []
        st.success("Cleared both Model A and Model B.")

# --- unify feature columns for the rest of the app ---
features_A = st.session_state.get("features_A") or []
features_B = st.session_state.get("features_B") or []
st.session_state["feature_cols"] = reconcile_features(features_A, features_B)

# For backward compatibility (if other code expects st.session_state.model):
# Prefer A if both present; you’ll likely call each explicitly anyway.
if "model" not in st.session_state or st.session_state["model"] is None:
    st.session_state["model"] = st.session_state.get("model_A") or st.session_state.get("model_B")

# tiny status line
mA = "loaded" if st.session_state.get("model_A") is not None else "—"
mB = "loaded" if st.session_state.get("model_B") is not None else "—"
st.caption(f"Model A: {mA} • Model B: {mB} • Features in use: {len(st.session_state['feature_cols'])}")

    

# ======== PREDICTION INPUTS (MANUAL + SYNTHETIC) ========
st.markdown("---")
st.subheader("🔮 Trying your prediction for electricity consumption :)")


# ---- Make available to the main app body ----
model = st.session_state.model
feature_cols = st.session_state.feature_cols

if model is None:
    st.info("👈 Load or train a model in the sidebar to begin.")
else:
    import numpy as np
    import pandas as pd

    # Detect if your model expects one-hot columns
    expects_one_hot = {
        "state": any(c.startswith("State_") for c in feature_cols),
        "clim_cat": any(c.startswith("Climate Category_") for c in feature_cols),
        "clim_region": any(c.startswith("Climate Region_") for c in feature_cols),
    }

    # One-hot column groups (if present)
    state_one_hot_cols = [c for c in feature_cols if c.startswith("State_")]
    cat_one_hot_cols = [c for c in feature_cols if c.startswith("Climate Category_")]
    region_one_hot_cols = [c for c in feature_cols if c.startswith("Climate Region_")]

    # Training data (if available) -> used to populate dropdown options
    df_train = st.session_state.get("training_df", None)

    def options_from_training(col_name, fallback=None):
        if df_train is not None and col_name in df_train.columns:
            vals = df_train[col_name].dropna().astype(str).unique().tolist()
            vals = sorted(vals)[:100]  # keep UI tidy
            if vals:
                return vals
        return fallback or []

    def blank_row(cols):
        """Create a single-row DataFrame initialized to zeros for all feature columns."""
        return pd.DataFrame([{c: 0 for c in cols}], columns=cols)

    def one_hot_from_choice(prefix_columns, chosen):
        """Map a selected label to 0/1 one-hot values for the given column group."""
        return {col: (1 if (col.endswith(chosen) or col == chosen) else 0) for col in prefix_columns}

    # UI tabs
    tab1, tab2 = st.tabs(["Manual single input", "Generate synthetic batch"])

    # ---------- Tab 1: Manual single input ----------
    with tab1:
      st.caption("Enter a single datapoint and get an immediate prediction.")

      # exact feature list, in the order your model expects
      feature_cols = [
          "Gross Private Domestic Investment Percentage Change",
          "GDP Percentage Change",
          "Solar Generation at Small-Scale by Commercial Sector",
          "Year",
          "Solar Net Generation by All Sectors",
          "Area Percentage Cold Lows",
          "Precipitation Anomaly",
          "Area Percentage Cold Highs",
          "Area Percentage Very Warm",
          "Average Temperature Summer",
          "Population (in thousands)",
          "Palmer Drought Severity Index",
          "Anomaly Level",
          "Energy-related CO2 Emissions",
          "Average Temperature Spring",
      ]

      # empty single-row dataframe
      user_row = pd.DataFrame({c: [0.0] for c in feature_cols})

      # define numeric widget specs (min, max, default, step, help)
      specs = {
          "Gross Private Domestic Investment Percentage Change": dict(
              min_value=-20.0, max_value=20.0, value=0.7, step=0.01,
              help="Quarterly % change in business investment. Normal ≈ -3 to +6; < -10 = recessionary; > +10 = boom."
          ),
          "GDP Percentage Change": dict(
              min_value=-10.0, max_value=10.0, value=3.0, step=0.1,
              help="Annual % change in GDP. Typical ≈ 2–4; < 0 = contraction; > 6 = rapid growth."
          ),
          "Solar Generation at Small-Scale by Commercial Sector": dict(
              min_value=0.0, max_value=3000.0, value=1150.0, step=0.001,
              help="Commercial small-scale solar generation (GWh). Hundreds = modest adoption; 1000+ = strong adoption."
          ),
          "Year": dict(
              min_value=1900, max_value=2100, value=2023, step=1,
              help="Calendar year of the observation (e.g., 1990–2025)."
          ),
          "Solar Net Generation by All Sectors": dict(
              min_value=0.0, max_value=20000.0, value=9000.0, step=0.001,
              help="Total solar generation across all sectors (GWh). 0–1000 = early stage; ~5000–12000 = mature/large grid penetration."
          ),
          "Area Percentage Cold Lows": dict(
              min_value=0.0, max_value=100.0, value=0.0, step=0.01,
              help="Share of area with unusually cold low temperatures (%). 0–5 = rare; 10–30 = widespread cold spell."
          ),
          "Precipitation Anomaly": dict(
              min_value=-10.0, max_value=10.0, value=0.0, step=0.01,
              help="Rain/snow deviation from normal (dataset units). -3 ≈ dry; 0 = average; +3 ≈ wet period."
          ),
          "Area Percentage Cold Highs": dict(
              min_value=0.0, max_value=100.0, value=0.0, step=0.01,
              help="Share of area with unusually cold daytime highs (%). 0–5 = isolated; 20%+ = widespread cold."
          ),
          "Area Percentage Very Warm": dict(
              min_value=0.0, max_value=100.0, value=10.0, step=0.01,
              help="Share of area with unusually hot conditions (%). 0–20 = mild; 40–60 = hot year; 60%+ = heatwave conditions."
          ),
          "Average Temperature Summer": dict(
              min_value=-5.0, max_value=5.0, value=1.2, step=0.01,
              help="Summer temperature anomaly (°C). ~0 = typical; +1 to +3 = hot; < -1 = cooler than usual."
          ),
          "Population (in thousands)": dict(
              min_value=50, max_value=40000, value=3000, step=1,
              help="Population in thousands (3,000 = 3 million and 40,000 = 40 mils). Typical US states ≈ 600 to 40,000."
          ),
          "Palmer Drought Severity Index": dict(
              min_value=-5.0, max_value=5.0, value=0.0, step=0.01,
              help="Hydrologic drought index. -5 = extreme drought; 0 = normal; +5 = very wet."
          ),
          "Anomaly Level": dict(
              min_value=0.0, max_value=5.0, value=1.0, step=0.1,
              help="General anomaly scoring (dataset-defined). 0 = none; ~1–2 = modest; 3–5 = strong anomaly."
          ),
          "Energy-related CO2 Emissions": dict(
              min_value=0.0, max_value=500.0, value=75.0, step=0.001,
              help="Energy CO₂ emissions (same unit as training; often million metric tons). 20–100 = small/medium state; 100–300+ = large."
          ),
          "Average Temperature Spring": dict(
              min_value=-5.0, max_value=5.0, value=0.5, step=0.01,
              help="Spring temperature anomaly (°C). ~0 = typical; +1 to +2 = warm spring; < -1 = cool spring."
          ),
      }



      # three columns for inputs
      c1, c2, c3 = st.columns(3)

      # ----- INPUT WIDGETS (loop only handles inputs) -----
      for i, col in enumerate(feature_cols):
          with [c1, c2, c3][i % 3]:
              cfg = specs[col]
              if col in ["Year", "Population (in thousands)"]:
                  user_row.at[0, col] = st.number_input(col, **cfg)
              else:
                  user_row.at[0, col] = float(st.number_input(col, **cfg))

      # ----- SINGLE PREVIEW (outside the loop) -----
      st.write("**Preview of input row**")
      st.dataframe(user_row.T.rename(columns={0: "value"}))

      # ----- PREDICT BUTTON + OUTPUT (outside the loop) -----
      if st.button("Predict (KNN vs Random Forest)", key="btn_predict_dual"):
          try:
              import numpy as np
              import matplotlib.pyplot as plt

              # grab both models from session (assume A=KNN, B=RF; swap labels if needed)
              model_A = st.session_state.get("model_A")
              model_B = st.session_state.get("model_B")

              if model_A is None or model_B is None:
                  st.error("Load both models in the sidebar (Model A and Model B) to compare.")
                  st.stop()

              # build X
              X = user_row.reindex(columns=feature_cols, fill_value=0)

              # predict helpers
              def predict2d(m, X_):
                  yp = np.asarray(m.predict(X_))
                  if yp.ndim == 1:
                      yp = yp.reshape(1, -1)
                  return yp

              yA = predict2d(model_A, X)
              yB = predict2d(model_B, X)

              # expect 3 outputs
              if yA.shape[1] != 3 or yB.shape[1] != 3:
                  st.error(f"Both models must output 3 targets. Got: A={yA.shape[1]} target(s), B={yB.shape[1]} target(s).")
                  st.stop()

              target_names = ["Residential", "Commercial", "Industrial"]
              units = (st.session_state.get("target_meta", {}) or {}).get("units", "MWh")

              vals_A = yA[0]
              vals_B = yB[0]

              # layout: 2 columns (left: KNN, right: Random Forest)
              left, right = st.columns(2)

              # ---- LEFT: KNN ----
              with left:
                  st.subheader("KNN")
                  mcols = st.columns(3)
                  for j, c in enumerate(mcols):
                      with c:
                          st.metric(target_names[j], f"{float(vals_A[j]):,.2f} {units}")

                  # bar (blue/green/red palette)
                  fig1, ax1 = plt.subplots(figsize=(2.8, 2.0), dpi=100)
                  ax1.bar(target_names, vals_A, color=["#4c72b0", "#55a868", "#c44e52"])
                  ax1.set_title("Predicted by Sector", fontsize=9, pad=3)
                  ax1.set_ylabel(units, fontsize=8)
                  ax1.tick_params(axis="x", labelrotation=20, labelsize=8)
                  ax1.tick_params(axis="y", labelsize=8)
                  fig1.tight_layout()
                  st.pyplot(fig1, clear_figure=True)

                  # pie (same palette)
                  totalA = float(np.sum(vals_A))
                  if totalA > 0:
                      fig2, ax2 = plt.subplots(figsize=(2.8, 2.0), dpi=100)
                      ax2.pie(
                          vals_A,
                          labels=target_names,
                          autopct=lambda p: f"{p:.1f}%",
                          startangle=90,
                          textprops={"fontsize": 7},
                          colors=["#4c72b0", "#55a868", "#c44e52"]
                      )
                      ax2.set_title("Share of Total", fontsize=9, pad=3)
                      fig2.tight_layout()
                      st.pyplot(fig2, clear_figure=True)

              # ---- RIGHT: Random Forest ----
              with right:
                  st.subheader("Random Forest")
                  mcols = st.columns(3)
                  for j, c in enumerate(mcols):
                      with c:
                          st.metric(target_names[j], f"{float(vals_B[j]):,.2f} {units}")

                  # bar (orange/purple/teal palette)
                  fig1, ax1 = plt.subplots(figsize=(2.8, 2.0), dpi=100)
                  ax1.bar(target_names, vals_B, color=["#dd8452", "#8172b3", "#64b5cd"])
                  ax1.set_title("Predicted by Sector", fontsize=9, pad=3)
                  ax1.set_ylabel(units, fontsize=8)
                  ax1.tick_params(axis="x", labelrotation=20, labelsize=8)
                  ax1.tick_params(axis="y", labelsize=8)
                  fig1.tight_layout()
                  st.pyplot(fig1, clear_figure=True)

                  # pie (same palette)
                  totalB = float(np.sum(vals_B))
                  if totalB > 0:
                      fig2, ax2 = plt.subplots(figsize=(2.8, 2.0), dpi=100)
                      ax2.pie(
                          vals_B,
                          labels=target_names,
                          autopct=lambda p: f"{p:.1f}%",
                          startangle=90,
                          textprops={"fontsize": 7},
                          colors=["#dd8452", "#8172b3", "#64b5cd"]
                      )
                      ax2.set_title("Share of Total", fontsize=9, pad=3)
                      fig2.tight_layout()
                      st.pyplot(fig2, clear_figure=True)

          except Exception as e:
              st.error(f"Prediction failed: {e}")

          

                        

   
    # ---------- Tab 2: Synthetic batch input ----------
    with tab2:
        st.caption("Generate synthetic samples with the exact same 15 features as Tab 1 (no plots here).")

        # number of rows + RNG seed
        num_samples = st.slider("Number of samples", 1, 50, 5, key="syn_n")
        rng_seed = st.number_input("Random seed", value=42, step=1, key="syn_seed")
        np.random.seed(int(rng_seed))

        # start with zeros to guarantee all expected columns
        synth = pd.DataFrame({c: np.zeros(num_samples) for c in feature_cols})

        # helper to set a column if it exists
        def setv(col, vals):
            if col in synth.columns:
                synth[col] = vals

        # === ranges aligned with Tab 1 specs ===
        setv("Gross Private Domestic Investment Percentage Change",
            np.random.uniform(-10.0, 10.0, num_samples))
        setv("GDP Percentage Change",
            np.random.uniform(-3.0, 6.0, num_samples))
        setv("Solar Generation at Small-Scale by Commercial Sector",
            np.random.uniform(0.0, 3000.0, num_samples))
        setv("Year",
            np.random.randint(1990, 2026, num_samples))
        setv("Solar Net Generation by All Sectors",
            np.random.uniform(0.0, 20000.0, num_samples))
        setv("Area Percentage Cold Lows",
            np.random.uniform(0.0, 100.0, num_samples))
        setv("Precipitation Anomaly",
            np.random.uniform(-5.0, 5.0, num_samples))
        setv("Area Percentage Cold Highs",
            np.random.uniform(0.0, 100.0, num_samples))
        setv("Area Percentage Very Warm",
            np.random.uniform(0.0, 100.0, num_samples))
        setv("Average Temperature Summer",
            np.random.uniform(-5.0, 5.0, num_samples))
        setv("Population (in thousands)",
            np.random.randint(50, 40001, num_samples))  # 50k–40,000k people
        setv("Palmer Drought Severity Index",
            np.random.uniform(-5.0, 5.0, num_samples))
        setv("Anomaly Level",
            np.random.uniform(0.0, 3.0, num_samples))
        setv("Energy-related CO2 Emissions",
            np.random.uniform(0.0, 500.0, num_samples))
        setv("Average Temperature Spring",
            np.random.uniform(-5.0, 5.0, num_samples))

        # preview
        st.write("**Synthetic batch preview**")
        st.dataframe(synth)

        # ===== Predict buttons =====
        dual_btn = st.button("Predict batch (KNN vs Random Forest)", key="btn_batch_predict_dual")
        # --- Dual-model batch predict (KNN vs RF) ---
        if dual_btn:
            try:
                model_A = st.session_state.get("model_A")
                model_B = st.session_state.get("model_B")
                if model_A is None or model_B is None:
                    st.error("Load both Model A and Model B in the sidebar to compare.")
                else:
                    X_batch = synth.reindex(columns=feature_cols, fill_value=0)

                    def predict2d(m, X_):
                        yp = np.asarray(m.predict(X_))
                        if yp.ndim == 1:
                            yp = yp.reshape(-1, 1)
                        return yp

                    yA = predict2d(model_A, X_batch)
                    yB = predict2d(model_B, X_batch)

                    if yA.shape[1] != 3 or yB.shape[1] != 3:
                        st.error(f"Both models must output 3 targets. Got A={yA.shape[1]}, B={yB.shape[1]}.")
                    else:
                        tnames = ["Residential", "Commercial", "Industrial"]
                        out = pd.DataFrame()
                        for i, tn in enumerate(tnames):
                            out[f"pred_{tn}_KNN"] = np.round(yA[:, i], 2)
                            out[f"pred_{tn}_RF"] = np.round(yB[:, i], 2)

                        st.dataframe(out)
                        st.download_button(
                            "Download predictions (A_vs_B).csv",
                            data=out.to_csv(index=False).encode("utf-8"),
                            file_name="synthetic_predictions_A_vs_B.csv",
                            mime="text/csv",
                            key="dl_batch_preds_dual",
                        )
            except Exception as e:
                st.error(f"Batch comparison failed: {e}")
