import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Rice Yield Analysis", page_icon="🌾", layout="wide")

st.title("🌾 Rice Yield Determinants Analysis")
st.subheader("La Fortuna, Veruela, Agusan del Sur")
st.write("Upload the survey CSV file to explore rice yield and compare machine-learning regression models.")

uploaded = st.file_uploader("Upload your survey CSV file", type=["csv"])

def find_col(columns, phrase):
    return next((c for c in columns if phrase.lower() in str(c).lower()), None)

if uploaded is None:
    st.info("Upload the CSV extracted from your survey ZIP file to begin.")
    st.markdown("""
    **What this app provides**
    - Dataset preview and missing-value summary
    - Rice yield calculation (sacks harvested ÷ cultivated area)
    - Exploratory charts and numeric correlation heatmap
    - Linear Regression, Decision Tree, and Random Forest comparison
    - Random Forest feature importance
    """)
    st.stop()

try:
    df = pd.read_csv(uploaded, encoding="utf-8-sig")
except Exception as exc:
    st.error(f"Could not read the CSV file: {exc}")
    st.stop()

df.columns = (df.columns.astype(str).str.replace("\n", " ", regex=False).str.strip())
for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].str.strip()

st.success(f"Loaded {len(df)} rows and {len(df.columns)} columns.")
with st.expander("Preview dataset"):
    st.dataframe(df.head(20), use_container_width=True)
    st.write("Dataset shape:", df.shape)
    st.dataframe(df.isna().sum().rename("Missing values"), use_container_width=True)

harvest_col = find_col(df.columns, "sacks of rice")
area_col = find_col(df.columns, "cultivated area")
consent_col = find_col(df.columns, "agree to participate")
trend_col = find_col(df.columns, "past three years")
name_col = find_col(df.columns, "full name")
timestamp_col = find_col(df.columns, "timestamp")
challenge_col = find_col(df.columns, "biggest challenge")

if harvest_col is None or area_col is None:
    st.error("Could not automatically identify the harvest and cultivated-area columns. Please check that your CSV has the original survey column names.")
    st.stop()

work = df.copy()
if consent_col:
    work = work[work[consent_col].astype(str).str.strip().str.lower().eq("yes")].copy()

work[harvest_col] = pd.to_numeric(work[harvest_col], errors="coerce")
work[area_col] = pd.to_numeric(work[area_col], errors="coerce")
work = work.dropna(subset=[harvest_col, area_col])
work = work[(work[harvest_col] >= 0) & (work[area_col] > 0)].copy()
work["Rice_Yield_Sacks_Per_Hectare"] = work[harvest_col] / work[area_col]

drop_cols = [c for c in [name_col, timestamp_col, consent_col, challenge_col] if c and c in work.columns]
analysis = work.drop(columns=drop_cols, errors="ignore")

target = "Rice_Yield_Sacks_Per_Hectare"
st.metric("Valid consenting records", len(analysis))
st.metric("Average rice yield (sacks/hectare)", f"{analysis[target].mean():.2f}")

tab1, tab2, tab3 = st.tabs(["Overview & EDA", "Model comparison", "Feature importance"])

with tab1:
    st.subheader("Rice yield distribution")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.histplot(analysis[target], bins=10, kde=True, ax=ax)
    ax.set_xlabel("Sacks per hectare")
    st.pyplot(fig)
    numeric = analysis.select_dtypes(include=np.number)
    if numeric.shape[1] >= 2:
        st.subheader("Correlation heatmap")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(numeric.corr(), annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
        st.pyplot(fig)
    if trend_col and trend_col in analysis.columns:
        st.subheader("Self-reported yield trend")
        st.bar_chart(analysis[trend_col].value_counts())

with tab2:
    st.subheader("Regression model evaluation")
    excluded = [target, harvest_col, area_col]
    if trend_col and trend_col in analysis.columns:
        excluded.append(trend_col)
    X = analysis.drop(columns=excluded, errors="ignore").copy()
    y = analysis[target].copy()
    X = X.loc[:, X.nunique(dropna=False) > 1]

    if len(X) < 8:
        st.warning("At least 8 valid records are needed for this simple train/test evaluation.")
    elif X.shape[1] == 0:
        st.warning("No usable predictor columns remain after excluding yield calculation inputs.")
    else:
        num_cols = X.select_dtypes(include=np.number).columns.tolist()
        cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        prep = ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

        estimators = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=3, min_samples_leaf=2, random_state=42),
            "Random Forest": RandomForestRegressor(n_estimators=250, max_depth=4, min_samples_leaf=2, random_state=42)
        }
        fitted = {}
        rows = []
        for name, estimator in estimators.items():
            pipe = Pipeline([("preprocessor", prep), ("model", estimator)])
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_test)
            fitted[name] = pipe
            rows.append({
                "Model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                "R2": r2_score(y_test, pred)
            })
        result = pd.DataFrame(rows).sort_values("RMSE")
        st.dataframe(result, use_container_width=True)
        best_name = result.iloc[0]["Model"]
        best_pred = fitted[best_name].predict(X_test)
        st.write(f"Lowest test RMSE: **{best_name}**")
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(y_test, best_pred)
        lo = min(float(y_test.min()), float(np.min(best_pred)))
        hi = max(float(y_test.max()), float(np.max(best_pred)))
        ax.plot([lo, hi], [lo, hi], "--")
        ax.set_xlabel("Actual yield (sacks/hectare)")
        ax.set_ylabel("Predicted yield (sacks/hectare)")
        ax.set_title("Actual vs predicted yield")
        st.pyplot(fig)
        st.download_button("Download model comparison CSV", result.to_csv(index=False), "model_comparison.csv", "text/csv")

with tab3:
    st.subheader("Random Forest feature importance")
    if len(analysis) >= 8:
        excluded = [target, harvest_col, area_col]
        if trend_col and trend_col in analysis.columns:
            excluded.append(trend_col)
        X = analysis.drop(columns=excluded, errors="ignore").copy()
        y = analysis[target].copy()
        X = X.loc[:, X.nunique(dropna=False) > 1]
        if X.shape[1] > 0:
            num_cols = X.select_dtypes(include=np.number).columns.tolist()
            cat_cols = X.select_dtypes(exclude=np.number).columns.tolist()
            prep = ColumnTransformer([
                ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
                ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat_cols)
            ])
            rf = Pipeline([("preprocessor", prep), ("model", RandomForestRegressor(n_estimators=250, max_depth=4, min_samples_leaf=2, random_state=42))])
            rf.fit(X, y)
            names = rf.named_steps["preprocessor"].get_feature_names_out()
            imp = pd.DataFrame({"Feature": names, "Importance": rf.named_steps["model"].feature_importances_}).sort_values("Importance", ascending=False).head(15)
            st.dataframe(imp, use_container_width=True)
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.barplot(data=imp, x="Importance", y="Feature", ax=ax)
            st.pyplot(fig)
            st.download_button("Download feature importance CSV", imp.to_csv(index=False), "feature_importance.csv", "text/csv")
        else:
            st.info("No predictors available for feature importance.")
    else:
        st.info("Not enough valid records for feature importance.")

st.caption("Research note: With a small survey sample, results are exploratory. Feature importance is predictive, not proof of causation. Confirm sack weights are comparable across respondents.")
