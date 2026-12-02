import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(
    page_title="Rice Yield Analysis | La Fortuna",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1400px;}
.hero {padding: 1.5rem 1.7rem; border-radius: 16px; background: linear-gradient(110deg,#e8f5e9,#f5fbf4); border: 1px solid #c8e6c9; margin-bottom: 1rem;}
.hero h1 {margin:0; color:#1b5e20;}
.hero p {margin:.45rem 0 0 0; color:#365b3a;}
.small-note {font-size:.88rem; color:#647067;}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🌾 Rice Yield Analysis Dashboard</h1>
<p>Rice production patterns, exploratory analysis, and machine-learning model evaluation</p>
<p class="small-note">Study area: La Fortuna, Veruela, Agusan del Sur</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("📂 Dataset")
    uploaded = st.file_uploader("Upload survey CSV", type=["csv"])
    st.caption("Upload the anonymized survey dataset. Do not upload names or other identifying information to a public repository.")
    st.divider()
    st.header("About this dashboard")
    st.write("This dashboard summarizes survey data and evaluates exploratory regression models.")
    st.caption("Results depend on the uploaded dataset and selected target definition.")

def find_col(columns, phrase):
    return next((c for c in columns if phrase.lower() in str(c).lower()), None)

if uploaded is None:
    st.info("Upload your anonymized survey CSV using the sidebar to display the dashboard.")
    st.markdown("""
    **Dashboard modules**
    - Dataset overview and data-quality checks
    - Rice-yield distribution and exploratory charts
    - Regression model comparison
    - Random Forest feature importance
    - Downloadable evaluation tables
    """)
    st.stop()

try:
    df = pd.read_csv(uploaded, encoding="utf-8-sig")
except Exception as exc:
    st.error(f"Unable to read CSV: {exc}")
    st.stop()

df.columns = df.columns.astype(str).str.replace("\n", " ", regex=False).str.strip()
for c in df.select_dtypes(include="object").columns:
    df[c] = df[c].str.strip()

harvest_col = find_col(df.columns, "sacks of rice")
area_col = find_col(df.columns, "cultivated area")
consent_col = find_col(df.columns, "agree to participate")
trend_col = find_col(df.columns, "past three years")
name_col = find_col(df.columns, "full name")
timestamp_col = find_col(df.columns, "timestamp")

if harvest_col is None or area_col is None:
    st.error("Required survey fields were not found. The CSV must contain columns identifying sacks of rice harvested and cultivated area. Check the original survey headers.")
    with st.expander("Detected column names"):
        st.write(df.columns.tolist())
    st.stop()

work = df.copy()
if consent_col:
    work = work[work[consent_col].astype(str).str.strip().str.lower().eq("yes")].copy()

work[harvest_col] = pd.to_numeric(work[harvest_col], errors="coerce")
work[area_col] = pd.to_numeric(work[area_col], errors="coerce")
work = work.dropna(subset=[harvest_col, area_col])
work = work[(work[harvest_col] >= 0) & (work[area_col] > 0)].copy()
work["Rice_Yield_Sacks_Per_Hectare"] = work[harvest_col] / work[area_col]

# Remove direct identifiers and timestamp from modeling/analysis.
sensitive_or_identifier = [c for c in [name_col, timestamp_col] if c and c in work.columns]
analysis = work.drop(columns=sensitive_or_identifier, errors="ignore")
target = "Rice_Yield_Sacks_Per_Hectare"

if len(analysis) == 0:
    st.warning("No valid rows remain after filtering consent and numeric harvest/area values.")
    st.stop()

# Summary metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Valid consenting records", f"{len(analysis):,}")
c2.metric("Average yield", f"{analysis[target].mean():.2f}", help="Sacks per hectare, calculated as sacks harvested divided by cultivated area.")
c3.metric("Median yield", f"{analysis[target].median():.2f}", help="Median sacks per hectare.")
c4.metric("Survey variables", f"{len(df.columns):,}")

with st.expander("Preview dataset and data quality"):
    st.dataframe(df.head(20), use_container_width=True)
    quality = pd.DataFrame({
        "Missing values": df.isna().sum(),
        "Missing (%)": (df.isna().mean() * 100).round(1),
        "Unique values": df.nunique(dropna=True)
    })
    st.subheader("Data quality summary")
    st.dataframe(quality, use_container_width=True)

overview, models_tab, importance_tab, notes_tab = st.tabs([
    "📊 Overview & EDA", "🤖 Model comparison", "🌱 Feature importance", "📝 Research notes"
])

with overview:
    st.subheader("Rice yield distribution")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(analysis[target], bins=min(10, max(4, int(np.sqrt(len(analysis))))), kde=True, ax=ax)
    ax.set_xlabel("Rice yield (sacks per hectare)")
    ax.set_ylabel("Number of respondents")
    ax.set_title("Distribution of calculated rice yield")
    st.pyplot(fig, use_container_width=True)
    st.caption("Interpretation: the histogram shows how calculated yield values are distributed among valid survey records.")

    numeric = analysis.select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        st.subheader("Correlation among numeric variables")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax, center=0)
        st.pyplot(fig, use_container_width=True)
        st.caption("Correlation describes association between numeric variables; it does not establish cause and effect.")

    if trend_col and trend_col in analysis.columns:
        st.subheader("Respondents' reported production trend")
        counts = analysis[trend_col].fillna("Not stated").value_counts()
        st.bar_chart(counts)
    st.download_button("⬇️ Download cleaned analysis data", analysis.to_csv(index=False), "rice_yield_cleaned_data.csv", "text/csv")

# Prepare predictors consistently
excluded = [target, harvest_col, area_col]
if trend_col and trend_col in analysis.columns:
    excluded.append(trend_col)
X = analysis.drop(columns=excluded, errors="ignore").copy()
y = analysis[target].copy()
X = X.loc[:, X.nunique(dropna=False) > 1]

num_cols = X.select_dtypes(include=np.number).columns.tolist()
cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()

def build_preprocessor():
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), num_cols))
    if cat_cols:
        transformers.append(("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop")

models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=2, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=2, random_state=42)
}

fitted_models = {}
evaluation = pd.DataFrame()

with models_tab:
    st.subheader("Regression model evaluation")
    st.write("Models are evaluated on a held-out test subset. Because the dataset contains a small number of respondents, results should be treated as exploratory.")
    if len(X) < 8 or X.shape[1] == 0:
        st.warning("Not enough valid records or predictor columns for model evaluation.")
    else:
        test_size = 0.25 if len(X) >= 12 else 0.30
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        rows = []
        for model_name, estimator in models.items():
            pipe = Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
            pipe.fit(X_train, y_train)
            predictions = pipe.predict(X_test)
            fitted_models[model_name] = pipe
            rows.append({
                "Model": model_name,
                "MAE": mean_absolute_error(y_test, predictions),
                "RMSE": np.sqrt(mean_squared_error(y_test, predictions)),
                "R²": r2_score(y_test, predictions)
            })
        evaluation = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
        st.dataframe(evaluation.style.format({"MAE":"{:.3f}", "RMSE":"{:.3f}", "R²":"{:.3f}"}), use_container_width=True)
        best_rmse = evaluation.iloc[0]["Model"]
        best_mae = evaluation.loc[evaluation["MAE"].idxmin(), "Model"]
        m1, m2 = st.columns(2)
        m1.metric("Lowest RMSE", best_rmse)
        m2.metric("Lowest MAE", best_mae)
        st.caption("Lower MAE and RMSE indicate smaller prediction errors. An R² below zero means the model performed worse than predicting the test-set mean.")
        best_pipe = fitted_models[best_rmse]
        pred = best_pipe.predict(X_test)
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(y_test, pred, alpha=.8)
        low = min(float(y_test.min()), float(np.min(pred)))
        high = max(float(y_test.max()), float(np.max(pred)))
        ax.plot([low, high], [low, high], linestyle="--")
        ax.set_xlabel("Actual yield (sacks/hectare)")
        ax.set_ylabel("Predicted yield (sacks/hectare)")
        ax.set_title(f"Actual vs. predicted yield — {best_rmse}")
        st.pyplot(fig, use_container_width=True)
        st.download_button("⬇️ Download model evaluation CSV", evaluation.to_csv(index=False), "model_comparison.csv", "text/csv")

        if (evaluation["R²"] < 0).all():
            st.warning("All evaluated models have negative R² on this test split. Do not describe the models as accurate or reliable predictors yet. Consider collecting more records, reviewing measurement quality, and using repeated cross-validation before drawing conclusions.")

with importance_tab:
    st.subheader("Random Forest feature importance")
    if len(X) >= 8 and X.shape[1] > 0:
        rf_pipe = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(n_estimators=300, max_depth=4, min_samples_leaf=2, random_state=42))
        ])
        rf_pipe.fit(X, y)
        feature_names = rf_pipe.named_steps["preprocessor"].get_feature_names_out()
        importance = pd.DataFrame({
            "Feature": feature_names,
            "Importance": rf_pipe.named_steps["model"].feature_importances_
        }).sort_values("Importance", ascending=False).head(15)
        st.dataframe(importance.style.format({"Importance":"{:.4f}"}), use_container_width=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=importance, x="Importance", y="Feature", ax=ax)
        ax.set_title("Top 15 Random Forest features")
        st.pyplot(fig, use_container_width=True)
        st.caption("Feature importance indicates how much a feature contributed to this fitted Random Forest model. It does not prove that the feature causes changes in rice yield.")
        st.download_button("⬇️ Download feature importance CSV", importance.to_csv(index=False), "feature_importance.csv", "text/csv")
    else:
        st.info("Not enough records or predictors to calculate feature importance.")

with notes_tab:
    st.subheader("How to interpret this dashboard")
    st.markdown("""
    - **Yield definition:** sacks harvested divided by cultivated area. Confirm that the area unit is hectares and that sack weights are comparable across respondents.
    - **MAE:** average absolute difference between actual and predicted yield, in sacks per hectare.
    - **RMSE:** prediction error measure that gives larger errors more weight.
    - **R²:** compares model performance with a simple mean-based baseline. Negative values indicate worse performance than that baseline on the evaluation sample.
    - **Feature importance:** a model-specific ranking of predictive contribution, not evidence of causation.
    """)
    st.warning("Research limitation: 39 valid records is a small sample for machine learning. Treat findings as exploratory, report the sample size, and avoid claiming generalizable predictive accuracy.")
    st.info("Before final submission, verify the questionnaire wording, units, consent filtering, and all calculated yield values against the approved research methodology.")

st.divider()
st.caption("Rice Yield Analysis Dashboard | Research and exploratory analysis")
