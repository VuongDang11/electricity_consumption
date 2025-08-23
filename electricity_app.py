import io
import joblib  
import pandas as pd
import streamlit as st
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Electricity Consumption Predictor", layout="wide")

st.title("⚡ Electricity Consumption Predictor")
st.caption("Bring your model or train a quick baseline — then test predictions with custom feature inputs.")

# --- Helpers ---
def infer_columns_from_model(model):
    if hasattr(model, "feature_names_in_"):
        return list(model.feature_names_in_)
    if isinstance(model, Pipeline):
        last = model.steps[-1][1]
        if hasattr(last, "feature_names_in_"):
            return list(last.feature_names_in_)
    return []

# Ensure prediction correct target labels
def ensure_target_meta(default_units="MWh"):
    """Ensure st.session_state.target_meta exists; if not, offer a tiny inline picker."""
    meta = st.session_state.get("target_meta") or {}
    sector = meta.get("sector")
    units = meta.get("units", default_units)
    name  = meta.get("name", "Electricity Consumption")

    if not sector:
        with st.expander("Label this prediction (only shown once)", expanded=True):
            sector_pick = st.radio("Target sector", ["Total","Residential","Commercial","Industrial"],
                                   index=0, horizontal=True, key="sec_inline")
            units_pick  = st.text_input("Units", value=units, key="units_inline")
            name_pick   = st.text_input("Display name", value=name, key="name_inline")
            if st.button("Apply label", key="btn_apply_inline_label"):
                st.session_state.target_meta = {"name": name_pick, "sector": sector_pick, "units": units_pick}
                st.success(f"Labeled as: {name_pick} • {sector_pick} ({units_pick})")

    # return whatever we currently have (might be empty pre-apply)
    return st.session_state.get("target_meta", {})


def knn_parity_plots(y_true_like, y_pred_like, target_names=None, title_prefix="KNN"):
    """
    y_true_like : pd.Series | pd.DataFrame | np.ndarray
    y_pred_like : np.ndarray shape (n_samples,) or (n_samples, n_targets)
    target_names: list[str] or None
    """
    # coerce y_true to DataFrame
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

    # coerce preds to 2D
    y_pred = np.asarray(y_pred_like)
    if y_pred.ndim == 1:
        y_pred = y_pred[:, None]

    # clip target_names to available columns
    n_t = min(y_pred.shape[1], len(tnames))
    tnames = tnames[:n_t]

    # show one figure per target (tabs are nice)
    tabs = st.tabs(tnames)
    for i, (tab, tgt) in enumerate(zip(tabs, tnames)):
        with tab:
            y_true_i = pd.to_numeric(y_true_df[tgt], errors="coerce").values
            y_pred_i = y_pred[:, i]

            # bounds for y=x line
            lo = float(np.nanmin([np.nanmin(y_true_i), np.nanmin(y_pred_i)]))
            hi = float(np.nanmax([np.nanmax(y_true_i), np.nanmax(y_pred_i)]))

            fig, ax = plt.subplots()
            ax.scatter(y_true_i, y_pred_i, alpha=0.7)
            ax.plot([lo, hi], [lo, hi], "k--", label="Perfect Prediction")
            ax.set_xlabel("Actual Values")
            ax.set_ylabel("Predicted Values")
            ax.set_title(f"{tgt}: Predicted vs Actual ({title_prefix})")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)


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

with st.sidebar:
    st.header("Model Source")
    st.write("Upload a scikit-learn model (.pkl / .joblib). Optionally provide a feature list (.json).")

    # Allow common model extensions so Streamlit doesn't block the file
    pkl_file = st.file_uploader("Model file (.pkl or .joblib)", type=["pkl", "joblib", "sav"])
    feat_json = st.file_uploader("Optional feature list (.json)", type=["json"])

    colA, colB = st.columns(2)
    with colA:
        apply_btn = st.button("Load model", key="btn_load_model")
    with colB:
        clear_btn = st.button("Clear loaded model", key="btn_clear_loaded_model")

    if clear_btn:
        st.session_state.model = None
        st.session_state.feature_cols = []
        st.success("Cleared loaded model.")

    if apply_btn:
        if pkl_file is None:
            st.warning("Please upload a model file (.pkl / .joblib).")
        else:
            try:
                raw = pkl_file.read()
                obj = joblib.load(io.BytesIO(raw))

                # Support plain model OR dict({"model": ..., "meta": {...}})
                if isinstance(obj, dict) and "model" in obj:
                    model = obj["model"]
                    # If saved meta exists, load it
                    meta = obj.get("meta", {})
                    if isinstance(meta, dict):
                        st.session_state.target_meta = meta
                else:
                    model = obj

                # Try to infer feature columns; allow override via JSON
                feature_cols = infer_columns_from_model(model)
                if feat_json is not None:
                    try:
                        feature_cols = json.load(feat_json)
                    except Exception as e:
                        st.error(f"Failed to parse feature JSON: {e}")

                if not hasattr(model, "predict"):
                    st.error("Uploaded object does not look like a scikit-learn model (no .predict method).")
                else:
                    st.session_state.model = model
                    st.session_state.feature_cols = feature_cols or []
                    if st.session_state.feature_cols:
                        st.success(f"Model loaded. Using {len(st.session_state.feature_cols)} feature columns.")
                    else:
                        st.info("Model loaded, but feature names were not inferred. "
                                "Upload a JSON feature list, or ensure your model exposes feature_names_in_.")
            except Exception as e:
                st.error(f"Failed to load model: {e}")
    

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
        user_row = blank_row(feature_cols)

        # Common raw columns we may expose as widgets (adjust to your schema)
        raw_numeric_candidates = [
            "Population (in thousands)", "Year", "Month", "Cooling Degree Days",
            "Palmer Drought Severity Index", "Palmer Z-index",
            "Area Percentage Urban Cluster", "Area Percentage Water",
            "Area Percentage Very Warm", "Area Percentage Very Cold",
            "Area Percentage Cold Highs", "Area Percentage Cold Lows",
            "Average Temperature Spring", "Average Temperature Summer", "Average Temperature Fall",
        ]

        # Layout numeric inputs nicely
        c1, c2, c3 = st.columns(3)

        for i, col in enumerate(raw_numeric_candidates):
            if col in feature_cols:
                with [c1, c2, c3][i % 3]:
                    if col == "Population (in thousands)":
                        user_row.at[0, col] = st.number_input(
                            col, min_value=50, max_value=30000, value=1000,
                            help="Typical range: 50 to 30,000 (thousands of people)"
                        )
                    elif col == "Year":
                        user_row.at[0, col] = st.number_input(
                            col, min_value=1900, max_value=2100, value=2023,
                            help="Year of observation, usually 2015–2025"
                        )
                    elif col == "Month":
                        user_row.at[0, col] = st.number_input(
                            col, min_value=1, max_value=12, value=1,
                            help="1 = January, 12 = December"
                        )
                    elif col == "Cooling Degree Days":
                        user_row.at[0, col] = st.number_input(
                            col, min_value=0, max_value=500, value=1,
                            help="Measure of cooling demand; typical range: 0–500"
                        )
                    elif col == "Palmer Drought Severity Index":
                        user_row.at[0, col] = st.number_input(
                            col, min_value=-5.0, max_value=5.0, value=0.0,
                            help="-5 = extreme drought, 0 = normal, +5 = extremely wet"
                        )
                    elif col == "Palmer Z-index":
                        user_row.at[0, col] = st.number_input(
                            col, min_value=-5.0, max_value=5.0, value=0.0,
                            help="Short-term moisture anomaly; typical range: -5 to +5"
                        )
                    elif col.startswith("Area Percentage"):
                        hi = 50.0 if "Water" in col else 100.0
                        user_row.at[0, col] = st.number_input(
                            col, min_value=0.0, max_value=hi, value=0.0,
                            help="Percentage of area; 0–100 for most, Water often ≤50"
                        )
                    elif col.startswith("Average Temperature"):
                        user_row.at[0, col] = st.number_input(
                            col, min_value=-20.0, max_value=50.0, value=0.0,
                            help="Seasonal average temperature (°C). Example range: -5 to +5 in anomalies."
                        )
                    else:
                        user_row.at[0, col] = st.number_input(col, value=0.0)

        # Categorical inputs (raw or one-hot)
        # State
        if "State" in feature_cols or state_one_hot_cols:
            if expects_one_hot["state"]:
                state_choices = sorted({c.split("State_")[-1] for c in state_one_hot_cols}) or ["NC"]
                chosen_state = st.selectbox(
                    "State", state_choices,
                    help="Select U.S. state abbreviation, e.g., NC = North Carolina"
                )
                for k, v in one_hot_from_choice(state_one_hot_cols, chosen_state).items():
                    user_row.at[0, k] = v
            else:
                states = options_from_training("State", fallback=["NC", "CA", "TX"])
                user_row.at[0, "State"] = st.selectbox(
                    "State", options=states,
                    help="Select U.S. state abbreviation, e.g., NC = North Carolina"
                )

        # Climate Category
        if "Climate Category" in feature_cols or cat_one_hot_cols:
            if expects_one_hot["clim_cat"]:
                cat_choices = sorted({c.split("Climate Category_")[-1] for c in cat_one_hot_cols}) or ["Normal", "Warm", "Cold"]
                chosen_cat = st.selectbox(
                    "Climate Category", cat_choices,
                    help="General climate category for the period"
                )
                for k, v in one_hot_from_choice(cat_one_hot_cols, chosen_cat).items():
                    user_row.at[0, k] = v
            else:
                categories = options_from_training("Climate Category", fallback=["Normal", "Warm", "Cold"])
                user_row.at[0, "Climate Category"] = st.selectbox(
                    "Climate Category", options=categories,
                    help="General climate category for the period"
                )

        # Climate Region
        if "Climate Region" in feature_cols or region_one_hot_cols:
            if expects_one_hot["clim_region"]:
                region_choices = sorted({c.split("Climate Region_")[-1] for c in region_one_hot_cols}) or [
                    "Northwest", "South", "Southeast", "Southwest", "West", "Upper Midwest",
                    "Ohio Valley", "Northern Rockies and Plains"
                ]
                chosen_region = st.selectbox(
                    "Climate Region", region_choices,
                    help="Broad U.S. climate region classification"
                )
                for k, v in one_hot_from_choice(region_one_hot_cols, chosen_region).items():
                    user_row.at[0, k] = v
            else:
                regions = options_from_training("Climate Region", fallback=[
                    "Northwest", "South", "Southeast", "Southwest", "West",
                    "Upper Midwest", "Ohio Valley", "Northern Rockies and Plains"
                ])
                user_row.at[0, "Climate Region"] = st.selectbox(
                    "Climate Region", options=regions,
                    help="Broad U.S. climate region classification"
                )

        st.write("**Preview of input row**")
        st.dataframe(user_row.T.rename(columns={0: "value"}))

        if st.button("Predict (single row)", key="btn_predict_single"):
            try:
                X = user_row.reindex(columns=feature_cols, fill_value=0)
                y_pred = model.predict(X)

                # --- normalize prediction shape ---
                y_pred = np.asarray(y_pred)
                if y_pred.ndim == 1:
                    y_pred = y_pred.reshape(1, -1)   # (1,) -> (1, n_targets)

                # --- labels & units ---
                meta = st.session_state.get("target_meta", {}) or {}
                units = meta.get("units", "MWh")
                target_names = meta.get("target_names")

                n_out = y_pred.shape[1]
                if not target_names or len(target_names) != n_out:
                    # sensible fallbacks
                    fallback = [
                        "Residential Electricity Consumption",
                        "Commercial Electricity Consumption",
                        "Industrial Electricity Consumption",
                    ]
                    target_names = fallback[:n_out] if n_out > 1 else ["Electricity Consumption"]

                # ===== 1) METRICS (this is the st.metric I was referring to) =====
                if n_out == 1:
                    val = f"{float(y_pred[0, 0]):,.2f} {units}"
                    st.metric(f"Predicted {target_names[0]}", val)
                else:
                    cols = st.columns(n_out)
                    for j, col in enumerate(cols):
                        with col:
                            short_name = target_names[j].replace(" Electricity Consumption", "")
                            val = f"{float(y_pred[0, j]):,.2f} {units}"
                            st.metric(f"Predicted {short_name}", val)

                # Plot the prediction by Sectors
                import matplotlib.pyplot as plt

                # Bar chart
                fig1, ax1 = plt.subplots()
                ax1.bar(target_names, y_pred[0])
                ax1.set_title("Predicted Consumption by Sector")
                ax1.set_ylabel(units)
                ax1.set_xticks(range(len(target_names)))
                ax1.set_xticklabels(target_names, rotation=20, ha="right")
                st.pyplot(fig1)

                # Pie chart (only if multi-output)
                if n_out > 1 and float(np.sum(y_pred[0])) > 0:
                    fig2, ax2 = plt.subplots()
                    ax2.pie(y_pred[0], labels=target_names, autopct=lambda p: f"{p:.1f}%")
                    ax2.set_title("Sector Share of Predicted Total")
                    st.pyplot(fig2)

            except Exception as e:
                st.error(f"Prediction failed: {e}")

                        

    # ---------- Tab 2: Synthetic batch ----------
    with tab2:
        st.caption("Generate up to 10 synthetic samples (no plots).")

        # --- controls ---
        num_samples = st.slider("Number of samples", 1, 50, 5, key="syn_n")
        rng_seed = st.number_input("Random seed", value=42, step=1, key="syn_seed")

        # --- random data generation ---
        np.random.seed(int(rng_seed))

        pop_min, pop_max = 50, 10000
        cdd_min, cdd_max = 0.0, 500.0
        area_pct_min, area_pct_max = 0.0, 100.0
        water_pct_min, water_pct_max = 0.0, 50.0
        temp_min, temp_max = -5.0, 5.0
        pdsimin, pdsimax = -5.0, 5.0
        zmin, zmax = -5.0, 5.0

        # Start with all-zero frame to guarantee all expected columns
        synth = pd.DataFrame({c: [0]*num_samples for c in feature_cols})

        def set_if_exists(df, col, vals):
            if col in df.columns:
                df[col] = vals

        set_if_exists(synth, "Population (in thousands)", np.random.randint(pop_min, pop_max+1, size=num_samples))
        set_if_exists(synth, "Year", np.random.randint(2015, 2025, size=num_samples))
        set_if_exists(synth, "Month", np.random.randint(1, 13, size=num_samples))
        set_if_exists(synth, "Cooling Degree Days", np.random.uniform(cdd_min, cdd_max, size=num_samples))
        set_if_exists(synth, "Palmer Drought Severity Index", np.random.uniform(pdsimin, pdsimax, size=num_samples))
        set_if_exists(synth, "Palmer Z-index", np.random.uniform(zmin, zmax, size=num_samples))
        set_if_exists(synth, "Area Percentage Urban Cluster", np.random.uniform(area_pct_min, area_pct_max, size=num_samples))
        set_if_exists(synth, "Area Percentage Water", np.random.uniform(water_pct_min, water_pct_max, size=num_samples))
        set_if_exists(synth, "Area Percentage Very Warm", np.random.uniform(area_pct_min, area_pct_max, size=num_samples))
        set_if_exists(synth, "Area Percentage Very Cold", np.random.uniform(area_pct_min, area_pct_max, size=num_samples))
        set_if_exists(synth, "Area Percentage Cold Highs", np.random.uniform(area_pct_min, area_pct_max, size=num_samples))
        set_if_exists(synth, "Area Percentage Cold Lows", np.random.uniform(area_pct_min, area_pct_max, size=num_samples))
        set_if_exists(synth, "Average Temperature Spring", np.random.uniform(temp_min, temp_max, size=num_samples))
        set_if_exists(synth, "Average Temperature Summer", np.random.uniform(temp_min, temp_max, size=num_samples))
        set_if_exists(synth, "Average Temperature Fall", np.random.uniform(temp_min, temp_max, size=num_samples))

        # Set exactly one one-hot per group (if your model expects them)
        if expects_one_hot["state"] and state_one_hot_cols:
            for i in range(num_samples):
                col = np.random.choice(state_one_hot_cols)
                synth.loc[i, state_one_hot_cols] = 0
                synth.loc[i, col] = 1

        if expects_one_hot["clim_cat"] and cat_one_hot_cols:
            for i in range(num_samples):
                col = np.random.choice(cat_one_hot_cols)
                synth.loc[i, cat_one_hot_cols] = 0
                synth.loc[i, col] = 1

        if expects_one_hot["clim_region"] and region_one_hot_cols:
            for i in range(num_samples):
                col = np.random.choice(region_one_hot_cols)
                synth.loc[i, region_one_hot_cols] = 0
                synth.loc[i, col] = 1

        st.write("**Synthetic batch preview**")
        st.dataframe(synth)

        if st.button("Predict (synthetic batch)", key="btn_predict_batch"):
            try:
                X_batch = synth.reindex(columns=feature_cols, fill_value=0)
                y_pred = model.predict(X_batch)

                # normalize to 2D
                y_pred = np.asarray(y_pred)
                if y_pred.ndim == 1:
                    y_pred = y_pred.reshape(-1, 1)

                # name output columns
                meta = st.session_state.get("target_meta", {}) or {}
                tnames = meta.get("target_names")
                n_out = y_pred.shape[1]
                if not tnames or len(tnames) != n_out:
                    # fallback names
                    if n_out == 3:
                        tnames = ["Residential", "Commercial", "Industrial"]
                    else:
                        tnames = [f"target_{i+1}" for i in range(n_out)]

                out = pd.DataFrame(y_pred, columns=[f"pred_{n}" for n in tnames])
                st.dataframe(out)

                st.download_button(
                    "Download predictions (.csv)",
                    data=out.to_csv(index=False).encode("utf-8"),
                    file_name="synthetic_predictions.csv",
                    mime="text/csv",
                    key="dl_batch_preds",
                )
            except Exception as e:
                st.error(f"Batch prediction failed: {e}")

            