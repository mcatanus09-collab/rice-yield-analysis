# Rice Yield Analysis – Data Mining Techniques

Research project: **Analysis of Rice Yield Determinants Using Data Mining Techniques in La Fortuna, Veruela, Agusan del Sur**

## Contents
- `notebooks/rice_yield_analysis.ipynb` – Google Colab/Jupyter notebook for data cleaning, EDA, correlation analysis, regression, feature importance, optional yield-trend classification, and export.
- `requirements.txt` – Python dependencies.
- `.gitignore` – excludes raw datasets and generated outputs by default.

## Run in Google Colab
1. Upload this repository ZIP to GitHub or extract it locally.
2. Open `notebooks/rice_yield_analysis.ipynb` in Google Colab.
3. Run cells from top to bottom.
4. When prompted, upload the original survey ZIP containing the CSV.

## Data privacy
The original survey data may contain respondent names and other identifying information. Do **not** commit the raw ZIP/CSV to a public repository. Keep the repository private unless you have permission and have properly anonymized the data. The notebook removes direct identifiers from its analysis dataset.

## Target variable
`Rice_Yield_Sacks_Per_Hectare = sacks harvested / cultivated area (hectares)`

Confirm that sack weights are comparable between respondents. The model excludes harvest sacks and cultivated area from predictors because they are used to calculate the target (to avoid target leakage).

## Limitations
The source survey has 39 responses and 26 columns. Results are exploratory. Predictive feature importance does not prove causation, and a small holdout test set can produce unstable metrics.
