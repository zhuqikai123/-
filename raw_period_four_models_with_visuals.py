from pathlib import Path
import inspect
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


def build_adaboost_classifier():
    base_tree = DecisionTreeClassifier(max_depth=2, random_state=42)
    sig = inspect.signature(AdaBoostClassifier.__init__)
    params = sig.parameters

    kwargs = {
        "n_estimators": 300,
        "learning_rate": 0.5,
        "random_state": 42,
    }

    if "estimator" in params:
        kwargs["estimator"] = base_tree
    elif "base_estimator" in params:
        kwargs["base_estimator"] = base_tree

    if "algorithm" in params:
        kwargs["algorithm"] = "SAMME"

    return AdaBoostClassifier(**kwargs)


def build_random_forest_classifier():
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )


def build_xgboost_classifier():
    try:
        from xgboost import XGBClassifier
    except ImportError as e:
        raise ImportError("XGBoost is not installed. Please run: pip install xgboost") from e

    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softmax",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
    )


def build_lightgbm_classifier():
    try:
        from lightgbm import LGBMClassifier
    except ImportError as e:
        raise ImportError("LightGBM is not installed. Please run: pip install lightgbm") from e

    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )


def build_models():
    return {
        "AdaBoost": build_adaboost_classifier(),
        "RandomForest": build_random_forest_classifier(),
        "XGBoost": build_xgboost_classifier(),
        "LightGBM": build_lightgbm_classifier(),
    }


def plot_confusion_matrix_heatmap(cm_array, class_labels, out_file, title):
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm_array, interpolation="nearest", aspect="auto")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Count")

    ax.set_xticks(np.arange(len(class_labels)))
    ax.set_yticks(np.arange(len(class_labels)))
    ax.set_xticklabels(class_labels, rotation=45, ha="right")
    ax.set_yticklabels(class_labels)

    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)

    threshold = cm_array.max() / 2.0 if cm_array.size > 0 else 0
    for i in range(cm_array.shape[0]):
        for j in range(cm_array.shape[1]):
            value = int(cm_array[i, j])
            ax.text(
                j, i, f"{value}",
                ha="center", va="center",
                color="white" if value > threshold else "black",
                fontsize=9
            )

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def plot_class_distribution(y_series, out_file, title):
    counts = y_series.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_title(title)
    ax.set_xlabel("Action class")
    ax.set_ylabel("Sample count")
    ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def plot_metric_bars(df, value_col, out_file, title, ylabel):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(df["model"], df[value_col])
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=20)
    for i, v in enumerate(df[value_col]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def plot_cv_with_errorbars(df, mean_col, std_col, out_file, title, ylabel):
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(df))
    ax.bar(x, df[mean_col], yerr=df[std_col], capsize=5)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"], rotation=20)
    ax.set_title(title)
    ax.set_xlabel("Model")
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, 1.05)
    for i, v in enumerate(df[mean_col]):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


def plot_per_class_f1(report_df, out_file, title):
    metric_df = report_df.copy()
    metric_df = metric_df.loc[
        ~metric_df.index.isin(["accuracy", "macro avg", "weighted avg"])
    ].copy()
    if metric_df.empty:
        return

    labels = metric_df.index.astype(str).tolist()
    values = metric_df["f1-score"].astype(float).values

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_xlabel("Action class")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=45)
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
DATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "period_data_allsensors_fourier.csv"
OUTPUT_FEATURE_FILE = DATA_DIR / "vector_valued_raw_period_features.csv"
OUTPUT_FEATURE_NAME_FILE = DATA_DIR / "vector_valued_raw_period_feature_columns.csv"
OUTPUT_GROUP_INFO_FILE = DATA_DIR / "vector_valued_raw_period_group_info.csv"
OUTPUT_TEST_FILE = DATA_DIR / "vector_valued_raw_period_ensemble_test_results.csv"
OUTPUT_CV_FILE = DATA_DIR / "vector_valued_raw_period_ensemble_cv_results.csv"
OUTPUT_DIR = DATA_DIR / "vector_valued_raw_period_ensemble_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_LEN = 45
META_COLS = {"sample_id", "action_id", "sensor_id", "period_index"}
DEFAULT_CHANNEL_COLS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y"]


def resample_curve(y, target_len=45):
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        return None
    x_old = np.linspace(0, 1, len(y))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, y)


def build_vector_valued_feature_table(df, channel_cols, target_len=45):
    sample_info = (
        df[["sample_id", "action_id"]]
        .drop_duplicates()
        .sort_values(["action_id", "sample_id"])
        .reset_index(drop=True)
    )
    sample_order = sample_info["sample_id"].tolist()

    feature_blocks = []
    group_meta = []

    for sensor_id in sorted(df["sensor_id"].dropna().unique()):
        df_sensor = df[df["sensor_id"] == sensor_id].copy()

        for channel in channel_cols:
            rows = []
            valid_sample_ids = []
            valid_action_ids = []

            for sid in sample_order:
                g = (
                    df_sensor[df_sensor["sample_id"] == sid]
                    .sort_values("period_index")
                    .reset_index(drop=True)
                )
                if g.empty:
                    continue

                y = g[channel].to_numpy(dtype=float)
                if np.all(~np.isfinite(y)):
                    continue

                y = np.where(np.isfinite(y), y, np.nan)
                if np.isnan(y).all():
                    continue

                if np.isnan(y).any():
                    y = pd.Series(y).interpolate(limit_direction="both").to_numpy()

                y_resampled = resample_curve(y, target_len=target_len)
                if y_resampled is None:
                    continue

                rows.append(y_resampled)
                valid_sample_ids.append(sid)
                valid_action_ids.append(int(g["action_id"].iloc[0]))

            if not rows:
                print(f"Skip sensor {sensor_id}, channel {channel}: no valid samples")
                continue

            arr = np.vstack(rows)
            group_name = f"sensor{int(sensor_id)}__{channel}"
            colnames = [f"{group_name}__t{i+1}" for i in range(arr.shape[1])]
            tmp = pd.DataFrame(arr, columns=colnames)
            tmp.insert(0, "action_id", valid_action_ids)
            tmp.insert(0, "sample_id", valid_sample_ids)
            feature_blocks.append(tmp)

            group_meta.append({
                "group_name": group_name,
                "sensor_id": int(sensor_id),
                "channel": channel,
                "n_timepoints": arr.shape[1],
                "n_samples": arr.shape[0],
            })
            print(f"Done {group_name}: {arr.shape[1]} time points")

    if not feature_blocks:
        raise ValueError("No vector-valued raw period features generated.")

    merged = feature_blocks[0].copy()
    for tmp in feature_blocks[1:]:
        merged = merged.merge(tmp, on=["sample_id", "action_id"], how="outer")

    merged = merged.sort_values(["action_id", "sample_id"]).reset_index(drop=True)
    group_meta_df = pd.DataFrame(group_meta)
    return merged, group_meta_df


df = pd.read_csv(INPUT_FILE)
print("Input shape:", df.shape)
print(df.head())

required_cols = ["sample_id", "action_id", "sensor_id", "period_index"]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

channel_cols = [c for c in DEFAULT_CHANNEL_COLS if c in df.columns]
if not channel_cols:
    channel_cols = [c for c in df.columns if c not in META_COLS]
if not channel_cols:
    raise ValueError("No valid raw signal channel columns found.")

print("\nDetected channel columns:", channel_cols)

feature_df, group_meta_df = build_vector_valued_feature_table(
    df,
    channel_cols=channel_cols,
    target_len=TARGET_LEN,
)

feature_df.to_csv(OUTPUT_FEATURE_FILE, index=False, encoding="utf-8-sig")
group_meta_df.to_csv(OUTPUT_GROUP_INFO_FILE, index=False, encoding="utf-8-sig")

print("\nFeature table shape:", feature_df.shape)
print(feature_df.head())

feature_cols = [c for c in feature_df.columns if c not in ["sample_id", "action_id"]]
X = feature_df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
y = feature_df["action_id"].copy()

label_map = {label: idx for idx, label in enumerate(sorted(y.unique()))}
inverse_label_map = {v: k for k, v in label_map.items()}
y_encoded = y.map(label_map)

plot_class_distribution(
    y,
    OUTPUT_DIR / "raw_period_class_distribution.png",
    "Class Distribution (Raw Period Dataset)"
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded,
)

pd.DataFrame({"feature_name": feature_cols}).to_csv(
    OUTPUT_FEATURE_NAME_FILE, index=False, encoding="utf-8-sig"
)

models = build_models()
test_results = []
cv_results = []
class_labels = sorted(y.unique())

for model_name, model in models.items():
    print("\n" + "=" * 70)
    print(f"Training model: {model_name}")
    print(model)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    y_test_original = pd.Series(y_test).map(inverse_label_map)
    y_pred_original = pd.Series(y_pred).map(inverse_label_map)

    cm = confusion_matrix(
        y_test_original,
        y_pred_original,
        labels=class_labels
    )
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{c}" for c in class_labels],
        columns=[f"Pred_{c}" for c in class_labels]
    )

    cm_csv = OUTPUT_DIR / f"{model_name.lower()}_raw_period_confusion_matrix.csv"
    cm_png = OUTPUT_DIR / f"{model_name.lower()}_raw_period_confusion_matrix_heatmap.png"
    report_csv = OUTPUT_DIR / f"{model_name.lower()}_raw_period_classification_report.csv"
    report_f1_png = OUTPUT_DIR / f"{model_name.lower()}_raw_period_per_class_f1.png"
    pred_csv = OUTPUT_DIR / f"{model_name.lower()}_raw_period_test_predictions.csv"

    cm_df.to_csv(cm_csv, encoding="utf-8-sig")

    report = classification_report(
        y_test_original,
        y_pred_original,
        labels=class_labels,
        output_dict=True,
        zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.to_csv(report_csv, encoding="utf-8-sig")

    plot_confusion_matrix_heatmap(
        cm,
        [str(c) for c in class_labels],
        cm_png,
        f"Confusion Matrix Heatmap ({model_name} + Raw Period Features)"
    )
    plot_per_class_f1(
        report_df,
        report_f1_png,
        f"Per-class F1 Score ({model_name} + Raw Period Features)"
    )

    pred_df = X_test.copy()
    pred_df.insert(0, "y_pred", y_pred_original.values)
    pred_df.insert(0, "y_true", y_test_original.values)
    pred_df.to_csv(pred_csv, index=False, encoding="utf-8-sig")

    test_results.append({
        "method": f"vector_valued_raw_period_{model_name}",
        "model": model_name,
        "n_features": X.shape[1],
        "n_groups": group_meta_df.shape[0],
        "target_len": TARGET_LEN,
        "test_accuracy": acc,
        "test_macro_f1": macro_f1,
        "test_weighted_f1": weighted_f1,
        "confusion_matrix_csv": str(cm_csv),
        "classification_report_csv": str(report_csv),
        "per_class_f1_png": str(report_f1_png),
        "prediction_csv": str(pred_csv),
    })

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_acc = cross_val_score(model, X, y_encoded, cv=cv, scoring="accuracy", n_jobs=-1)
    cv_macro_f1 = cross_val_score(model, X, y_encoded, cv=cv, scoring="f1_macro", n_jobs=-1)
    cv_weighted_f1 = cross_val_score(model, X, y_encoded, cv=cv, scoring="f1_weighted", n_jobs=-1)

    cv_results.append({
        "method": f"vector_valued_raw_period_{model_name}",
        "model": model_name,
        "n_features": X.shape[1],
        "n_groups": group_meta_df.shape[0],
        "target_len": TARGET_LEN,
        "cv_mean_accuracy": cv_acc.mean(),
        "cv_std_accuracy": cv_acc.std(),
        "cv_mean_macro_f1": cv_macro_f1.mean(),
        "cv_std_macro_f1": cv_macro_f1.std(),
        "cv_mean_weighted_f1": cv_weighted_f1.mean(),
        "cv_std_weighted_f1": cv_weighted_f1.std(),
    })

result_df = pd.DataFrame(test_results).sort_values(
    ["test_accuracy", "test_macro_f1", "test_weighted_f1"], ascending=False
)
cv_result_df = pd.DataFrame(cv_results).sort_values(
    ["cv_mean_accuracy", "cv_mean_macro_f1", "cv_mean_weighted_f1"], ascending=False
)

result_df.to_csv(OUTPUT_TEST_FILE, index=False, encoding="utf-8-sig")
cv_result_df.to_csv(OUTPUT_CV_FILE, index=False, encoding="utf-8-sig")

plot_metric_bars(
    result_df,
    "test_accuracy",
    OUTPUT_DIR / "raw_period_test_accuracy_comparison.png",
    "Test Accuracy Comparison (Raw Period)",
    "Accuracy"
)
plot_metric_bars(
    result_df,
    "test_macro_f1",
    OUTPUT_DIR / "raw_period_test_macro_f1_comparison.png",
    "Test Macro F1 Comparison (Raw Period)",
    "Macro F1"
)
plot_metric_bars(
    result_df,
    "test_weighted_f1",
    OUTPUT_DIR / "raw_period_test_weighted_f1_comparison.png",
    "Test Weighted F1 Comparison (Raw Period)",
    "Weighted F1"
)

plot_cv_with_errorbars(
    cv_result_df,
    "cv_mean_accuracy",
    "cv_std_accuracy",
    OUTPUT_DIR / "raw_period_cv_accuracy_comparison.png",
    "CV Accuracy Comparison with Std (Raw Period)",
    "CV Accuracy"
)
plot_cv_with_errorbars(
    cv_result_df,
    "cv_mean_macro_f1",
    "cv_std_macro_f1",
    OUTPUT_DIR / "raw_period_cv_macro_f1_comparison.png",
    "CV Macro F1 Comparison with Std (Raw Period)",
    "CV Macro F1"
)
plot_cv_with_errorbars(
    cv_result_df,
    "cv_mean_weighted_f1",
    "cv_std_weighted_f1",
    OUTPUT_DIR / "raw_period_cv_weighted_f1_comparison.png",
    "CV Weighted F1 Comparison with Std (Raw Period)",
    "CV Weighted F1"
)

print("\nSaved:")
print(OUTPUT_FEATURE_FILE)
print(OUTPUT_GROUP_INFO_FILE)
print(OUTPUT_FEATURE_NAME_FILE)
print(OUTPUT_TEST_FILE)
print(OUTPUT_CV_FILE)
print(OUTPUT_DIR)
