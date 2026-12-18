# %% [markdown]
# # Airline Passenger Satisfaction — Machine Learning Pipeline
# End-to-end training, evaluation, and model export script organized in
# Jupyter-notebook-style numbered sections (`# %%`).

# %%
# ==============================================================================
# Step 1: Import Libraries & Configure Reproducibility
# ==============================================================================
from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

# Suppress noisy warnings so console output stays clean and readable
warnings.filterwarnings("ignore")

# Fix random seed globally so train/test splits and models are 100% reproducible
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Clean visual style for all EDA and evaluation figures
sns.set_theme(style="whitegrid", palette="Set2")

# Resolve project folders relative to this script
PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
EDA_DIR = PROJECT_DIR / "eda_charts"
MODELS_DIR = PROJECT_DIR / "models"

EDA_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def detect_dataset_csv() -> Path:
    """Locate the dataset CSV in data/ first, then fall back to the workspace root."""
    preferred = DATA_DIR / "airline_passenger_satisfaction.csv"
    if preferred.exists():
        return preferred

    candidates = sorted(DATA_DIR.glob("*.csv")) + sorted(WORKSPACE_DIR.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No CSV file found in {DATA_DIR} or {WORKSPACE_DIR}."
        )
    return candidates[0]


print("=== Step 1: Libraries Imported Successfully ===")
print(f"RANDOM_STATE = {RANDOM_STATE}")
print(f"pandas:      {pd.__version__}")
print(f"numpy:       {np.__version__}")
print(f"matplotlib:  {plt.matplotlib.__version__}")
print(f"seaborn:     {sns.__version__}")

# %%
# ==============================================================================
# Step 2: Load Dataset
# ==============================================================================
csv_path = detect_dataset_csv()
df = pd.read_csv(csv_path)

print("\n=== Step 2: Load Dataset ===")
print(f"Loaded file: {csv_path}")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print("\nColumn data types:")
print(df.dtypes)
print("\nFirst 5 rows:")
print(df.head())

# %%
# ==============================================================================
# Step 3: Initial Data Exploration
# ==============================================================================
print("\n=== Step 3: Initial Data Exploration ===")
print("\nDataset .info():")
df.info()

print("\nSummary statistics (.describe()):")
print(df.describe().T[["count", "mean", "std", "min", "50%", "max"]])

print("\nTarget column ('Satisfaction') distribution & class balance:")
target_counts = df["Satisfaction"].value_counts(dropna=False)
target_pct = df["Satisfaction"].value_counts(normalize=True, dropna=False) * 100
balance_df = pd.DataFrame({"Count": target_counts, "Percentage (%)": target_pct.round(2)})
print(balance_df)

print("\nUnique values in every categorical column:")
categorical_cols = df.select_dtypes(include="object").columns.tolist()
for col in categorical_cols:
    uniques = df[col].unique().tolist()
    print(f"  - {col} ({len(uniques)}): {uniques}")

# %%
# ==============================================================================
# Step 4: Data Cleaning
# ==============================================================================
print("\n=== Step 4: Data Cleaning ===")

# 1. Inspect and impute missing values
missing_before = df.isna().sum()
print("Columns with missing values before cleaning:")
print(missing_before[missing_before > 0])

# Why median imputation for 'Arrival Delay':
# Flight delays are heavily right-skewed (median = 0 min, max > 1,500 min).
# Using the median avoids inflating imputed values with rare extreme delays.
arrival_delay_median = df["Arrival Delay"].median()
df["Arrival Delay"] = df["Arrival Delay"].fillna(arrival_delay_median)
print(f"Imputed 'Arrival Delay' NaNs with median = {arrival_delay_median}")

# 2. Remove exact duplicate rows if any exist
dup_count = df.duplicated().sum()
df = df.drop_duplicates().reset_index(drop=True)
print(f"Duplicates found & removed: {dup_count}")

# 3. Drop pure identifier columns ('ID' carries no passenger-experience signal)
if "ID" in df.columns:
    df = df.drop(columns=["ID"])
    print("Dropped pure identifier column: 'ID'")

# 4. Inspect zeros in the 14 service-rating columns (scale 0-5)
rating_cols = [
    "Departure and Arrival Time Convenience",
    "Ease of Online Booking",
    "Check-in Service",
    "Online Boarding",
    "Gate Location",
    "On-board Service",
    "Seat Comfort",
    "Leg Room Service",
    "Cleanliness",
    "Food and Drink",
    "In-flight Service",
    "In-flight Wifi Service",
    "In-flight Entertainment",
    "Baggage Handling",
]

# Why keep 0s as-is instead of imputing them:
# In this survey, 0 denotes 'Not Applicable / Not Used' rather than a missing value.
# For instance, passengers with In-flight Wifi Service == 0 are ~99.7% satisfied,
# so replacing 0 with the median would destroy strong predictive signal.
# Tree-based models naturally isolate 0 via a threshold split (<= 0.5),
# and keeping 0-5 intact preserves a clean 1:1 schema for the web app sliders.
zero_summary = (df[rating_cols] == 0).sum()
print("\nZero ('Not Applicable') counts in service-rating columns (kept as-is):")
print(zero_summary[zero_summary > 0])
print(f"Remaining missing values after cleaning: {df.isna().sum().sum()}")
print(f"Cleaned dataset shape: {df.shape[0]:,} rows x {df.shape[1]} columns")

# %%
# ==============================================================================
# Step 5: Exploratory Data Analysis (EDA)
# ==============================================================================
print("\n=== Step 5: Exploratory Data Analysis ===")

# Helper binary column for computing satisfaction rates in EDA plots
df["_target_bin"] = (df["Satisfaction"] == "Satisfied").astype(int)

# 5.1 Target variable count plot
fig, ax = plt.subplots(figsize=(7, 5))
order = ["Neutral or Dissatisfied", "Satisfied"]
sns.countplot(data=df, x="Satisfaction", order=order, palette=["#e76f51", "#2a9d8f"], ax=ax)
total_rows = len(df)
for patch in ax.patches:
    count = int(patch.get_height())
    pct = 100 * count / total_rows
    ax.annotate(
        f"{count:,}\n({pct:.1f}%)",
        (patch.get_x() + patch.get_width() / 2, count),
        ha="center",
        va="bottom",
        fontsize=10,
        fontweight="bold",
    )
ax.set_title("Passenger Satisfaction Distribution", fontsize=14, fontweight="bold", pad=12)
ax.set_xlabel("Satisfaction")
ax.set_ylabel("Number of Passengers")
ax.set_ylim(0, df["Satisfaction"].value_counts().max() * 1.15)
fig.tight_layout()
fig.savefig(EDA_DIR / "01_target_distribution.png", dpi=150)
plt.close(fig)

# 5.2 Satisfaction rate by Class, Type of Travel, Customer Type, and Gender
cat_features = ["Class", "Type of Travel", "Customer Type", "Gender"]
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, col in zip(axes.flat, cat_features):
    rates = (
        df.groupby(col)["_target_bin"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
        .reset_index()
    )
    sns.barplot(data=rates, x=col, y="_target_bin", palette="viridis", ax=ax)
    for patch in ax.patches:
        val = patch.get_height()
        ax.annotate(
            f"{val:.1f}%",
            (patch.get_x() + patch.get_width() / 2, val),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_title(f"Satisfaction Rate by {col}", fontsize=12, fontweight="bold")
    ax.set_ylabel("Satisfied (%)")
    ax.set_xlabel("")
    ax.set_ylim(0, 100)
fig.suptitle("Satisfaction Rate Across Passenger Segments", fontsize=15, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(EDA_DIR / "02_satisfaction_by_categoricals.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# 5.3 Distribution plots for Age and Flight Distance vs Satisfaction
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(
    data=df,
    x="Age",
    hue="Satisfaction",
    bins=30,
    kde=True,
    stat="density",
    common_norm=False,
    palette={"Neutral or Dissatisfied": "#e76f51", "Satisfied": "#2a9d8f"},
    ax=axes[0],
)
axes[0].set_title("Age Distribution by Satisfaction", fontsize=12, fontweight="bold")

sns.histplot(
    data=df,
    x="Flight Distance",
    hue="Satisfaction",
    bins=35,
    kde=True,
    stat="density",
    common_norm=False,
    palette={"Neutral or Dissatisfied": "#e76f51", "Satisfied": "#2a9d8f"},
    ax=axes[1],
)
axes[1].set_title("Flight Distance Distribution by Satisfaction", fontsize=12, fontweight="bold")
fig.tight_layout()
fig.savefig(EDA_DIR / "03_age_and_distance_distributions.png", dpi=150)
plt.close(fig)

# 5.4 Correlation heatmap of all numeric features + binary target
numeric_df = df.select_dtypes(include=[np.number]).rename(columns={"_target_bin": "Satisfied (Target)"})
corr_matrix = numeric_df.corr()
fig, ax = plt.subplots(figsize=(15, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
    square=True,
    linewidths=0.4,
    annot_kws={"size": 7},
    ax=ax,
)
ax.set_title("Correlation Heatmap of Numeric Features", fontsize=14, fontweight="bold", pad=12)
fig.tight_layout()
fig.savefig(EDA_DIR / "04_correlation_heatmap.png", dpi=150)
plt.close(fig)

# 5.5 Bar plots showing average satisfaction (%) vs each 0-5 service-rating column
fig, axes = plt.subplots(4, 4, figsize=(18, 16))
for ax, col in zip(axes.flat, rating_cols):
    rating_rates = (
        df.groupby(col)["_target_bin"]
        .mean()
        .mul(100)
        .reset_index()
    )
    sns.barplot(data=rating_rates, x=col, y="_target_bin", color="#3b82f6", ax=ax)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Rating (0 = N/A, 1-5)")
    ax.set_ylabel("Satisfied (%)")
    ax.set_ylim(0, 105)

# Hide unused subplot panels (16 slots for 14 rating columns)
for extra_ax in axes.flat[len(rating_cols):]:
    extra_ax.set_visible(False)

fig.suptitle("Average Satisfaction Rate (%) by Service Rating (0-5)", fontsize=16, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(EDA_DIR / "05_service_ratings_vs_satisfaction.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# Remove temporary EDA helper column before feature engineering
df = df.drop(columns=["_target_bin"])

saved_charts = sorted(p.name for p in EDA_DIR.glob("*.png"))
print(f"Saved {len(saved_charts)} EDA charts to {EDA_DIR}:")
for name in saved_charts:
    print(f"  - {name}")

# %%
# ==============================================================================
# Step 6: Feature Engineering & Encoding
# ==============================================================================
print("\n=== Step 6: Feature Engineering & Encoding ===")

# Encode target explicitly with LabelEncoder and verify Satisfied == 1
target_encoder = LabelEncoder()
y = target_encoder.fit_transform(df["Satisfaction"])
# LabelEncoder sorts alphabetically: 'Neutral or Dissatisfied' -> 0, 'Satisfied' -> 1
target_mapping = {
    cls: int(idx) for idx, cls in enumerate(target_encoder.classes_)
}
print(f"Target encoding mapping: {target_mapping}")
assert target_mapping["Satisfied"] == 1, "Expected 'Satisfied' to encode to 1"

X_raw = df.drop(columns=["Satisfaction"])

# Separate categorical and numeric feature columns in fixed order
categorical_feature_cols = ["Gender", "Customer Type", "Type of Travel", "Class"]
numeric_feature_cols = [c for c in X_raw.columns if c not in categorical_feature_cols]

# Why One-Hot Encoding (drop="first") for categorical features:
# - 'Class' has 3 distinct cabin tiers ('Business', 'Economy', 'Economy Plus').
#   Label-encoding them alphabetically (0, 1, 2) would impose a false linear order
#   and spacing for Logistic Regression.
# - OneHotEncoder(drop="first") encodes all 4 categoricals cleanly as binary
#   indicators without multicollinearity while keeping a single fitted encoder
#   object that can transform unseen inference requests identically.
ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
encoded_cat_array = ohe.fit_transform(X_raw[categorical_feature_cols])
encoded_cat_cols = ohe.get_feature_names_out(categorical_feature_cols).tolist()

X_encoded = pd.concat(
    [
        X_raw[numeric_feature_cols].reset_index(drop=True),
        pd.DataFrame(encoded_cat_array, columns=encoded_cat_cols),
    ],
    axis=1,
)

feature_columns = X_encoded.columns.tolist()
print(f"Total model input features after encoding: {len(feature_columns)}")
print(f"Encoded categorical columns added: {encoded_cat_cols}")

# %%
# ==============================================================================
# Step 7: Train-Test Split (80/20 Stratified)
# ==============================================================================
print("\n=== Step 7: Train-Test Split ===")
X_train, X_test, y_train, y_test = train_test_split(
    X_encoded,
    y,
    test_size=0.20,
    stratify=y,
    random_state=RANDOM_STATE,
)

print(f"X_train shape: {X_train.shape} | y_train positive rate: {y_train.mean()*100:.2f}%")
print(f"X_test  shape: {X_test.shape} | y_test  positive rate: {y_test.mean()*100:.2f}%")

# %%
# ==============================================================================
# Step 8: Feature Scaling
# ==============================================================================
print("\n=== Step 8: Feature Scaling ===")
# Fit StandardScaler ONLY on training data so test statistics never leak into training
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
print(f"StandardScaler fitted on X_train and saved to {MODELS_DIR / 'scaler.joblib'}")

# %%
# ==============================================================================
# Step 9: Model Building (4 Classifiers with Overfitting Controls)
# ==============================================================================
print("\n=== Step 9: Model Building ===")

# 9.1 Logistic Regression (L2 regularization keeps weights well-conditioned)
lr_model = LogisticRegression(C=1.0, max_iter=1000, random_state=RANDOM_STATE)
lr_model.fit(X_train_scaled, y_train)
print("Trained Logistic Regression.")

# 9.2 Decision Tree Classifier (small GridSearchCV on depth/leaf size to prevent overfitting)
dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=RANDOM_STATE),
    param_grid={"max_depth": [10, 14, 18], "min_samples_leaf": [15, 30, 50]},
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
)
dt_grid.fit(X_train_scaled, y_train)
dt_model = dt_grid.best_estimator_
print(f"Trained Decision Tree (best params: {dt_grid.best_params_}).")

# 9.3 Random Forest Classifier (depth & leaf constraints avoid memorizing training noise)
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_leaf=5,
    max_features="sqrt",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
rf_model.fit(X_train_scaled, y_train)
print("Trained Random Forest Classifier.")

# 9.4 XGBoost Classifier (regularized boosting with subsampling to maximize generalization)
xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.85,
    colsample_bytree=0.85,
    min_child_weight=5,
    reg_lambda=2.0,
    eval_metric="logloss",
    n_jobs=-1,
    random_state=RANDOM_STATE,
)
xgb_model.fit(X_train_scaled, y_train)
print("Trained XGBClassifier.")

models = {
    "Logistic Regression": lr_model,
    "Decision Tree": dt_model,
    "Random Forest": rf_model,
    "XGBoost": xgb_model,
}

# %%
# ==============================================================================
# Step 10: Model Evaluation & Comparison
# ==============================================================================
print("\n=== Step 10: Model Evaluation & Comparison ===")

comparison_rows = []
roc_curves = {}
conf_matrices = {}

for name, model in models.items():
    train_pred = model.predict(X_train_scaled)
    test_pred = model.predict(X_test_scaled)
    test_prob = model.predict_proba(X_test_scaled)[:, 1]

    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    prec = precision_score(y_test, test_pred)
    rec = recall_score(y_test, test_pred)
    f1 = f1_score(y_test, test_pred)
    roc_auc = roc_auc_score(y_test, test_prob)
    cm = confusion_matrix(y_test, test_pred)

    conf_matrices[name] = cm
    fpr, tpr, _ = roc_curve(y_test, test_prob)
    roc_curves[name] = (fpr, tpr, roc_auc)

    comparison_rows.append(
        {
            "Model": name,
            "Train Accuracy": round(train_acc, 4),
            "Test Accuracy": round(test_acc, 4),
            "Overfit Gap": round(train_acc - test_acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1-Score": round(f1, 4),
            "ROC-AUC": round(roc_auc, 4),
        }
    )

    print(f"\n--- {name} ---")
    print(
        f"Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f} | "
        f"Gap: {train_acc - test_acc:+.4f} | ROC-AUC: {roc_auc:.4f}"
    )
    print("Confusion Matrix:")
    print(cm)
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            test_pred,
            target_names=["Neutral or Dissatisfied", "Satisfied"],
            digits=4,
        )
    )

comparison_df = (
    pd.DataFrame(comparison_rows)
    .sort_values(by="Test Accuracy", ascending=False)
    .reset_index(drop=True)
)
print("\n=== Model Comparison Summary ===")
print(comparison_df.to_string(index=False))

best_row = comparison_df.iloc[0]
best_model_name = best_row["Model"]
best_model = models[best_model_name]
print(
    f"\nWINNER: {best_model_name} achieves the highest test accuracy "
    f"({best_row['Test Accuracy']:.4f}, F1={best_row['F1-Score']:.4f}, "
    f"ROC-AUC={best_row['ROC-AUC']:.4f}, Train-Test Gap={best_row['Overfit Gap']:.4f})."
)

# 10.1 Grouped bar chart of Test Accuracy, F1-Score, and ROC-AUC
plot_df = comparison_df.melt(
    id_vars="Model",
    value_vars=["Test Accuracy", "F1-Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score",
)
fig, ax = plt.subplots(figsize=(10, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric", palette="Set2", ax=ax)
for patch in ax.patches:
    h = patch.get_height()
    if h > 0:
        ax.annotate(
            f"{h:.3f}",
            (patch.get_x() + patch.get_width() / 2, h),
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
        )
ax.set_title("Model Performance Comparison (Test Set)", fontsize=14, fontweight="bold", pad=12)
ax.set_ylim(0.75, 1.03)
ax.set_ylabel("Score")
ax.set_xlabel("")
ax.legend(title="Metric", loc="lower right")
fig.tight_layout()
fig.savefig(EDA_DIR / "06_model_comparison.png", dpi=150)
plt.close(fig)

# 10.2 ROC curves comparison
fig, ax = plt.subplots(figsize=(8, 6))
for name, (fpr, tpr, auc_val) in roc_curves.items():
    ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
ax.set_title("ROC Curves Across Classifiers", fontsize=14, fontweight="bold")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc="lower right")
fig.tight_layout()
fig.savefig(EDA_DIR / "07_roc_curves.png", dpi=150)
plt.close(fig)

# 10.3 Confusion matrices grid
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, (name, cm) in zip(axes.flat, conf_matrices.items()):
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Neutral/Dissat", "Satisfied"],
        yticklabels=["Neutral/Dissat", "Satisfied"],
        ax=ax,
    )
    ax.set_title(f"{name}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.suptitle("Confusion Matrices (Test Set)", fontsize=14, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(EDA_DIR / "08_confusion_matrices.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# %%
# ==============================================================================
# Step 11: Feature Importance & Artifact Persistence
# ==============================================================================
print("\n=== Step 11: Feature Importance & Artifact Persistence ===")

best_importances = pd.Series(
    best_model.feature_importances_, index=feature_columns
).sort_values(ascending=False)
rf_importances = pd.Series(
    rf_model.feature_importances_, index=feature_columns
).sort_values(ascending=False)

print(f"\nTop 10 Features — {best_model_name} (Winner):")
print(best_importances.head(10).round(4))

print("\nTop 10 Features — Random Forest (Comparison):")
print(rf_importances.head(10).round(4))

# Plot top 12 features for Winner vs Random Forest side by side
fig, axes = plt.subplots(1, 2, figsize=(15, 7))
top_best = best_importances.head(12).sort_values()
top_best.plot(kind="barh", color="#2a9d8f", ax=axes[0])
axes[0].set_title(f"Top 12 Features — {best_model_name} (Winner)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Importance Score")

top_rf = rf_importances.head(12).sort_values()
top_rf.plot(kind="barh", color="#3b82f6", ax=axes[1])
axes[1].set_title("Top 12 Features — Random Forest (Comparison)", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Importance Score")

fig.tight_layout()
fig.savefig(EDA_DIR / "09_feature_importance.png", dpi=150)
plt.close(fig)

# Persist all inference artifacts with joblib
encoders_bundle = {
    "ohe": ohe,
    "categorical_feature_cols": categorical_feature_cols,
    "numeric_feature_cols": numeric_feature_cols,
    "target_encoder": target_encoder,
    "arrival_delay_median": float(arrival_delay_median),
    "best_model_name": best_model_name,
    "raw_feature_columns": categorical_feature_cols + numeric_feature_cols,
}

joblib.dump(best_model, MODELS_DIR / "best_model.joblib")
joblib.dump(encoders_bundle, MODELS_DIR / "encoders.joblib")
joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")
comparison_df.to_csv(MODELS_DIR / "model_comparison.csv", index=False)

print(f"\nSaved artifacts to {MODELS_DIR}:")
for artifact in sorted(MODELS_DIR.iterdir()):
    print(f"  - {artifact.name} ({artifact.stat().st_size:,} bytes)")
