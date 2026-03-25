# ============================================================
# ONE-CELL: Train + Visual Diagnostics + SHAP + LIME (Cardio)
# ============================================================

import os, sys, subprocess, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_val_score,
    learning_curve, validation_curve
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    RocCurveDisplay, PrecisionRecallDisplay,
    roc_auc_score, average_precision_score, brier_score_loss
)
from sklearn.calibration import CalibrationDisplay


# -----------------------------
# 0) Reproducibility + style
# -----------------------------
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 5)


# -----------------------------
# 1) Load data
# -----------------------------
DATA_PATH = "cardio_clean.csv"
TARGET = "cardio"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"File not found: {DATA_PATH}. Put it in the same folder as the notebook.")

df = pd.read_csv(DATA_PATH)
if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' not found. Columns: {list(df.columns)}")

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

print("Data shape:", df.shape)
print("Target balance:\n", y.value_counts(normalize=True).rename("proportion"))


# -----------------------------
# 2) Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)


# -----------------------------
# 3) Model (Pipeline = scaler + RF)
# -----------------------------
pipe = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("rf", RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1
    ))
])

pipe.fit(X_train, y_train)
print("\nModel trained.")


# -----------------------------
# 4) Cross-validation (train only)
# -----------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
print(f"\n5-fold CV F1-macro: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")


# -----------------------------
# 5) Test evaluation
# -----------------------------
y_pred = pipe.predict(X_test)
y_proba = pipe.predict_proba(X_test)[:, 1]

print("\nClassification report (test):")
print(classification_report(y_test, y_pred, digits=4))

print("Test F1-macro:", f1_score(y_test, y_pred, average="macro"))
print("Test ROC-AUC:", roc_auc_score(y_test, y_proba))
print("Test PR-AUC (Avg Precision):", average_precision_score(y_test, y_proba))
print("Test Brier score:", brier_score_loss(y_test, y_proba))


# -----------------------------
# 6) Visual diagnostics
# -----------------------------
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.ravel()

# (a) Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0])
axes[0].set_title("Confusion Matrix")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("True")

# (b) ROC Curve
RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[1])
axes[1].set_title("ROC Curve")

# (c) Precision-Recall Curve
PrecisionRecallDisplay.from_predictions(y_test, y_proba, ax=axes[2])
axes[2].set_title("Precision-Recall Curve")

# (d) Calibration curve
CalibrationDisplay.from_predictions(y_test, y_proba, n_bins=10, strategy="quantile", ax=axes[3])
axes[3].set_title("Calibration Curve")

# (e) Predicted probability distribution
sns.histplot(y_proba, bins=30, kde=True, ax=axes[4])
axes[4].set_title("Predicted Probability Histogram (class=1)")
axes[4].set_xlabel("P(cardio=1)")

# (f) Feature importance (Top 15)
rf = pipe.named_steps["rf"]
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
topk = importances.head(15)[::-1]
axes[5].barh(topk.index, topk.values)
axes[5].set_title("Feature Importances (Top 15)")
axes[5].set_xlabel("Importance")

plt.tight_layout()
plt.show()


# -----------------------------
# 7) Learning curve (train size vs score)
# -----------------------------
train_sizes = np.linspace(0.1, 1.0, 8)
sizes, train_scores, val_scores = learning_curve(
    pipe, X_train, y_train,
    cv=cv, scoring="f1_macro", n_jobs=-1,
    train_sizes=train_sizes, shuffle=True, random_state=RANDOM_STATE
)

train_mean = train_scores.mean(axis=1)
train_std  = train_scores.std(axis=1)
val_mean   = val_scores.mean(axis=1)
val_std    = val_scores.std(axis=1)

plt.figure(figsize=(9, 5))
plt.plot(sizes, train_mean, marker="o", label="Train F1-macro")
plt.fill_between(sizes, train_mean-train_std, train_mean+train_std, alpha=0.2)
plt.plot(sizes, val_mean, marker="o", label="CV F1-macro")
plt.fill_between(sizes, val_mean-val_std, val_mean+val_std, alpha=0.2)
plt.title("Learning Curve (F1-macro)")
plt.xlabel("Training samples")
plt.ylabel("F1-macro")
plt.legend()
plt.show()


# -----------------------------
# 8) Validation curve (max_depth)
# -----------------------------
# KEEPING your original param_range (including None), but fixing plotting so it doesn't break.
param_range = [None, 5, 10, 15, 20, 30]
train_scores_v, val_scores_v = validation_curve(
    pipe, X_train, y_train,
    param_name="rf__max_depth",
    param_range=param_range,
    cv=cv, scoring="f1_macro", n_jobs=-1
)

tr_m = train_scores_v.mean(axis=1)
tr_s = train_scores_v.std(axis=1)
va_m = val_scores_v.mean(axis=1)
va_s = val_scores_v.std(axis=1)

# FIX: plot against numeric indices, then label ticks with the original values (including None)
x_plot = np.arange(len(param_range))
x_labels = ["None" if v is None else str(v) for v in param_range]

plt.figure(figsize=(9, 5))
plt.plot(x_plot, tr_m, marker="o", label="Train F1-macro")
plt.fill_between(x_plot, tr_m-tr_s, tr_m+tr_s, alpha=0.2)
plt.plot(x_plot, va_m, marker="o", label="CV F1-macro")
plt.fill_between(x_plot, va_m-va_s, va_m+va_s, alpha=0.2)
plt.title("Validation Curve (rf__max_depth)")
plt.xlabel("max_depth")
plt.ylabel("F1-macro")
plt.xticks(x_plot, x_labels)
plt.legend()
plt.show()


# -----------------------------
# 9) SHAP (global + 1 local)
# -----------------------------
def _pip_install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

try:
    import shap
except Exception:
    _pip_install("shap")
    import shap

# sample for speed
sample_n = min(500, len(X_test))
X_shap = X_test.sample(sample_n, random_state=RANDOM_STATE)

# IMPORTANT: explain the RF with the SAME representation it sees (scaled)
X_shap_scaled = pipe.named_steps["scaler"].transform(X_shap)
X_shap_scaled_df = pd.DataFrame(X_shap_scaled, columns=X.columns, index=X_shap.index)

explainer = shap.TreeExplainer(pipe.named_steps["rf"])

# Robust across SHAP versions:
# - some accept check_additivity in shap_values()
# - newer SHAP prefers explainer(X, check_additivity=False) returning Explanation
shap_values = None
try:
    # Newer API (often returns shap.Explanation)
    shap_values = explainer(X_shap_scaled_df, check_additivity=False)
except Exception:
    try:
        # Older API
        shap_values = explainer.shap_values(X_shap_scaled_df, check_additivity=False)
    except TypeError:
        shap_values = explainer.shap_values(X_shap_scaled_df)

# Slice "positive class" consistently
# 1) Old API: list [class0, class1]
if isinstance(shap_values, list) and len(shap_values) == 2:
    shap_pos = shap_values[1]
# 2) New API: Explanation with (n, p, 2)
elif hasattr(shap_values, "values") and getattr(shap_values.values, "ndim", 0) == 3 and shap_values.values.shape[-1] == 2:
    shap_pos = shap_values[..., 1]
else:
    shap_pos = shap_values

print("\nSHAP ready. Plotting global summary...")
try:
    # summary_plot works best with feature names in a DataFrame
    shap.summary_plot(shap_pos, X_shap_scaled_df, show=True)
except Exception as e:
    print("SHAP summary_plot failed (likely backend/version issue). Error:", str(e))

# local explanation (one instance)
idx0 = 0
x0_raw = X_shap.iloc[[idx0]]
x0_scaled = pipe.named_steps["scaler"].transform(x0_raw)
x0_scaled_df = pd.DataFrame(x0_scaled, columns=X.columns, index=x0_raw.index)

print("\nSHAP local explanation (first sampled row)...")
try:
    # Preferred (new SHAP): waterfall
    sv0 = explainer(x0_scaled_df, check_additivity=False)
    if hasattr(sv0, "values") and sv0.values.ndim == 3 and sv0.values.shape[-1] == 2:
        sv0 = sv0[..., 1]
    shap.plots.waterfall(sv0[0], show=False)
    plt.tight_layout()
    plt.show()
except Exception:
    # Fallback (old SHAP): force_plot
    try:
        sv0 = explainer.shap_values(x0_scaled_df)
        if isinstance(sv0, list) and len(sv0) == 2:
            sv0_pos = sv0[1]
            base = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        else:
            sv0_pos = sv0
            base = explainer.expected_value if not isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        shap.force_plot(base, sv0_pos[0], x0_scaled_df.iloc[0], feature_names=X.columns, matplotlib=True)
        plt.show()
    except Exception as e:
        print("SHAP local plot failed. Error:", str(e))


# -----------------------------
# 10) LIME (one local explanation)
# -----------------------------
try:
    from lime.lime_tabular import LimeTabularExplainer
except Exception:
    _pip_install("lime")
    from lime.lime_tabular import LimeTabularExplainer

class_names = ["0 (no cardio)", "1 (cardio)"]
lime_explainer = LimeTabularExplainer(
    training_data=X_train.values,
    feature_names=X.columns.tolist(),
    class_names=class_names,
    mode="classification",
    discretize_continuous=True,
    random_state=RANDOM_STATE
)

# Wrapper to guarantee LIME's expected signature:
# input: np.array (n_samples, n_features) -> output: (n_samples, n_classes)
def lime_predict_fn(x_numpy):
    x_df = pd.DataFrame(x_numpy, columns=X.columns)
    return pipe.predict_proba(x_df)

# pick one test instance to explain
i = 0
x_instance = X_test.iloc[i].values

exp = lime_explainer.explain_instance(
    data_row=x_instance,
    predict_fn=lime_predict_fn,
    num_features=10
)

print("\nLIME explanation (top 10 features) for X_test row 0:")
for feat, weight in exp.as_list():
    print(f"{feat}: {weight:+.4f}")

# Try notebook visualization (optional)
try:
    exp.show_in_notebook(show_table=True)
except Exception:
    pass

# (Optional extra plot that works in many environments)
try:
    fig = exp.as_pyplot_figure()
    plt.tight_layout()
    plt.show()
except Exception:
    pass
