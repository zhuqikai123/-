from pathlib import Path
import inspect
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")

try:
    import shap
except Exception as e:
    raise ImportError("请先安装 shap: pip install shap") from e

try:
    from xgboost import XGBClassifier
except Exception as e:
    raise ImportError("请先安装 xgboost: pip install xgboost") from e

try:
    from lightgbm import LGBMClassifier
except Exception as e:
    raise ImportError("请先安装 lightgbm: pip install lightgbm") from e


# =========================================================
# 1. 路径
# =========================================================
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
DATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_SCORE_FILE = DATA_DIR / "grouped_fpca_scores_by_sensor_channel.csv"

OUTPUT_ROOT = DATA_DIR / "shap_four_models_grouped_fpca"
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

BACKGROUND_SIZE = 80
EXPLAIN_SIZE = 120
RANDOM_STATE = 42


# =========================================================
# 2. 构建模型
# =========================================================
def build_adaboost():
    base_tree = DecisionTreeClassifier(max_depth=2, random_state=RANDOM_STATE)
    sig = inspect.signature(AdaBoostClassifier.__init__)
    params = sig.parameters

    kwargs = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "random_state": RANDOM_STATE,
    }

    if "estimator" in params:
        kwargs["estimator"] = base_tree
    elif "base_estimator" in params:
        kwargs["base_estimator"] = base_tree

    return AdaBoostClassifier(**kwargs)


def build_random_forest():
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def build_xgboost(num_classes):
    return XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        use_label_encoder=False,
    )


def build_lightgbm():
    return LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )


# =========================================================
# 3. 解析特征名
# =========================================================
def parse_feature_name(name: str):
    parts = str(name).split("__")
    if len(parts) >= 4:
        sensor = parts[0]
        measurement = parts[1]
        axis = parts[2]
        fpc = parts[3]
    else:
        sensor = "UNKNOWN"
        measurement = "UNKNOWN"
        axis = "UNKNOWN"
        fpc = "UNKNOWN"
    return sensor, measurement, axis, fpc


# =========================================================
# 4. 工具函数：兼容多种 SHAP 输出格式
#    统一转成 (n_classes, n_samples, n_features)
# =========================================================
def unify_shap_values(values, n_classes, n_samples, n_features):
    if isinstance(values, list):
        shap_array = np.stack(values, axis=0)

    elif isinstance(values, np.ndarray):
        if values.ndim == 3:
            # 常见情况1: (n_samples, n_features, n_classes)
            if values.shape == (n_samples, n_features, n_classes):
                shap_array = np.transpose(values, (2, 0, 1))
            # 常见情况2: (n_classes, n_samples, n_features)
            elif values.shape == (n_classes, n_samples, n_features):
                shap_array = values
            # 其他情况
            elif values.shape[2] == n_classes:
                shap_array = np.transpose(values, (2, 0, 1))
            elif values.shape[0] == n_classes:
                shap_array = values
            else:
                raise ValueError(f"Unexpected SHAP array shape: {values.shape}")

        elif values.ndim == 2:
            # 二分类或某些情况下返回 (n_samples, n_features)
            shap_array = values[np.newaxis, :, :]

        else:
            raise ValueError(f"Unexpected SHAP array ndim: {values.ndim}")

    else:
        raise ValueError("Unsupported SHAP output format")

    return shap_array


# =========================================================
# 5. 工具函数：保存条形图
# =========================================================
def save_bar_plot(df_plot, xcol, ycol, title, out_file, top_n=20):
    top_df = df_plot.head(min(top_n, len(df_plot))).copy()

    plt.figure(figsize=(10, 8))
    plt.barh(top_df[xcol][::-1], top_df[ycol][::-1])
    plt.xlabel(ycol)
    plt.ylabel(xcol)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()


# =========================================================
# 6. 读取数据
# =========================================================
df = pd.read_csv(INPUT_SCORE_FILE)

print("Input shape:", df.shape)
print(df.head())

required_cols = ["sample_id", "action_id"]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

feature_cols = [c for c in df.columns if c not in ["sample_id", "action_id"]]
if len(feature_cols) == 0:
    raise ValueError("No grouped FPCA feature columns found.")

X = df[feature_cols].copy()
y = df["action_id"].copy()

X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)

label_map = {label: idx for idx, label in enumerate(sorted(y.unique()))}
inverse_label_map = {v: k for k, v in label_map.items()}
y_encoded = y.map(label_map)

print("\nFeature shape:", X.shape)
print("Class distribution:")
print(y.value_counts().sort_index())
print("Label map:", label_map)


# =========================================================
# 7. 划分训练/测试集
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y_encoded
)

bg_n = min(BACKGROUND_SIZE, len(X_train))
ex_n = min(EXPLAIN_SIZE, len(X_test))

background = X_train.sample(n=bg_n, random_state=RANDOM_STATE)
X_explain = X_test.sample(n=ex_n, random_state=RANDOM_STATE)

print("\nTrain shape:", X_train.shape)
print("Test shape:", X_test.shape)
print("Background shape:", background.shape)
print("Explain shape:", X_explain.shape)


# =========================================================
# 8. 四个模型
# =========================================================
models = {
    "AdaBoost": build_adaboost(),
    "RandomForest": build_random_forest(),
    "XGBoost": build_xgboost(num_classes=len(label_map)),
    "LightGBM": build_lightgbm(),
}

summary_metrics = []


# =========================================================
# 9. 循环计算四个模型的 SHAP
# =========================================================
for model_name, model in models.items():
    print("\n" + "=" * 80)
    print(f"Processing model: {model_name}")
    print(model)

    model_dir = OUTPUT_ROOT / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------
    # 9.1 训练模型
    # -----------------------------
    model.fit(X_train, y_train)
    pred_test = model.predict(X_test)

    acc = accuracy_score(y_test, pred_test)
    macro_f1 = f1_score(y_test, pred_test, average="macro")
    weighted_f1 = f1_score(y_test, pred_test, average="weighted")

    test_metrics = pd.DataFrame([
        {
            "model": model_name,
            "accuracy": acc,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": X_train.shape[1],
            "background_size": len(background),
            "explain_size": len(X_explain),
        }
    ])

    test_metrics_file = model_dir / f"{model_name.lower()}_grouped_fpca_test_metrics_for_shap.csv"
    test_metrics.to_csv(test_metrics_file, index=False, encoding="utf-8-sig")

    summary_metrics.append(test_metrics.iloc[0].to_dict())

    print(f"{model_name} Accuracy: {acc:.4f}")
    print(f"{model_name} Macro-F1: {macro_f1:.4f}")
    print(f"{model_name} Weighted-F1: {weighted_f1:.4f}")

    # -----------------------------
    # 9.2 SHAP 计算
    # -----------------------------
    # 统一使用 predict_proba，和你原脚本保持一致
    explainer = shap.Explainer(model.predict_proba, background)
    shap_exp = explainer(X_explain)
    values = shap_exp.values

    shap_array = unify_shap_values(
        values=values,
        n_classes=len(label_map),
        n_samples=X_explain.shape[0],
        n_features=X_explain.shape[1],
    )

    # 多分类：先取绝对值，再对类别维聚合，避免正负抵消
    # shap_absmean_over_class: (n_samples, n_features)
    shap_absmean_over_class = np.mean(np.abs(shap_array), axis=0)

    # 每个特征在样本维度上的平均绝对 SHAP
    mean_abs_shap = np.mean(shap_absmean_over_class, axis=0)

    feature_imp_df = pd.DataFrame({
        "feature_name": X_explain.columns,
        "mean_abs_shap": mean_abs_shap
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    # -----------------------------
    # 9.3 解析特征名并聚合
    # -----------------------------
    parsed = feature_imp_df["feature_name"].apply(parse_feature_name)
    feature_imp_df["sensor"] = parsed.apply(lambda x: x[0])
    feature_imp_df["measurement"] = parsed.apply(lambda x: x[1])
    feature_imp_df["axis"] = parsed.apply(lambda x: x[2])
    feature_imp_df["fpc"] = parsed.apply(lambda x: x[3])

    feature_imp_df["sensor_measurement_axis"] = (
        feature_imp_df["sensor"] + "__" +
        feature_imp_df["measurement"] + "__" +
        feature_imp_df["axis"]
    )

    group_df = (
        feature_imp_df.groupby("sensor_measurement_axis", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    sensor_df = (
        feature_imp_df.groupby("sensor", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    measurement_df = (
        feature_imp_df.groupby("measurement", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    axis_df = (
        feature_imp_df.groupby("axis", as_index=False)["mean_abs_shap"]
        .sum()
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    print("\nTop feature importance:")
    print(feature_imp_df.head(20))

    print("\nTop sensor_measurement_axis importance:")
    print(group_df.head(20))

    print("\nTop sensor importance:")
    print(sensor_df.head(20))

    print("\nTop measurement importance:")
    print(measurement_df.head(20))

    print("\nTop axis importance:")
    print(axis_df.head(20))

    # -----------------------------
    # 9.4 保存 CSV
    # -----------------------------
    output_feature_shap = model_dir / f"shap_feature_importance_grouped_fpca_{model_name.lower()}.csv"
    output_group_shap = model_dir / f"shap_sensor_measurement_axis_importance_{model_name.lower()}.csv"
    output_sensor_shap = model_dir / f"shap_sensor_importance_{model_name.lower()}.csv"
    output_measurement_shap = model_dir / f"shap_measurement_importance_{model_name.lower()}.csv"
    output_axis_shap = model_dir / f"shap_axis_importance_{model_name.lower()}.csv"

    feature_imp_df.to_csv(output_feature_shap, index=False, encoding="utf-8-sig")
    group_df.to_csv(output_group_shap, index=False, encoding="utf-8-sig")
    sensor_df.to_csv(output_sensor_shap, index=False, encoding="utf-8-sig")
    measurement_df.to_csv(output_measurement_shap, index=False, encoding="utf-8-sig")
    axis_df.to_csv(output_axis_shap, index=False, encoding="utf-8-sig")

    # -----------------------------
    # 9.5 画条形图
    # -----------------------------
    output_bar_group = model_dir / f"shap_bar_sensor_measurement_axis_{model_name.lower()}.png"
    output_bar_sensor = model_dir / f"shap_bar_sensor_{model_name.lower()}.png"
    output_bar_measurement = model_dir / f"shap_bar_measurement_{model_name.lower()}.png"
    output_bar_axis = model_dir / f"shap_bar_axis_{model_name.lower()}.png"

    save_bar_plot(
        group_df,
        "sensor_measurement_axis",
        "mean_abs_shap",
        f"Top Sensor-Measurement-Axis Importance by SHAP ({model_name})",
        output_bar_group,
        top_n=20
    )

    save_bar_plot(
        sensor_df,
        "sensor",
        "mean_abs_shap",
        f"Sensor Importance by SHAP ({model_name})",
        output_bar_sensor,
        top_n=20
    )

    save_bar_plot(
        measurement_df,
        "measurement",
        "mean_abs_shap",
        f"Measurement Importance by SHAP ({model_name})",
        output_bar_measurement,
        top_n=20
    )

    save_bar_plot(
        axis_df,
        "axis",
        "mean_abs_shap",
        f"Axis Importance by SHAP ({model_name})",
        output_bar_axis,
        top_n=20
    )

    # -----------------------------
    # 9.6 画蜂群图 / summary plot
    # -----------------------------
    output_summary_plot = model_dir / f"shap_summary_grouped_fpca_{model_name.lower()}_absmean.png"

    plt.figure()
    shap.summary_plot(shap_absmean_over_class, X_explain, show=False)
    plt.title(f"SHAP Beeswarm ({model_name})")
    plt.tight_layout()
    plt.savefig(output_summary_plot, dpi=300, bbox_inches="tight")
    plt.close()

    print("\nSaved files for", model_name)
    print(test_metrics_file)
    print(output_feature_shap)
    print(output_group_shap)
    print(output_sensor_shap)
    print(output_measurement_shap)
    print(output_axis_shap)
    print(output_bar_group)
    print(output_bar_sensor)
    print(output_bar_measurement)
    print(output_bar_axis)
    print(output_summary_plot)


# =========================================================
# 10. 保存四个模型的汇总指标
# =========================================================
summary_metrics_df = pd.DataFrame(summary_metrics)
summary_metrics_file = OUTPUT_ROOT / "shap_four_models_test_metrics_summary.csv"
summary_metrics_df.to_csv(summary_metrics_file, index=False, encoding="utf-8-sig")

print("\n" + "=" * 80)
print("All done.")
print("Summary metrics saved to:")
print(summary_metrics_file)
print("All model outputs saved under:")
print(OUTPUT_ROOT)
