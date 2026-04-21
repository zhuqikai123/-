
from pathlib import Path
import re
import numpy as np
import pandas as pd
import pickle

try:
    from skfda.representation.basis import FourierBasis, FDataBasis
    from skfda.preprocessing.dim_reduction import FPCA
except Exception as e:
    raise ImportError("请先安装 scikit-fda: pip install scikit-fda") from e

# =========================================================
# 1. 路径
# =========================================================
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
DATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "fourier_coefficients_allsensors_bychannel.csv"

OUTPUT_SCORE_FILE = DATA_DIR / "grouped_fpca_scores_by_sensor_channel.csv"
OUTPUT_GROUPINFO_FILE = DATA_DIR / "grouped_fpca_group_info.csv"
OUTPUT_MODEL_FILE = DATA_DIR / "grouped_fpca_models_by_sensor_channel.pkl"

# 每个 group（sensor × measurement × axis）保留几个 FPC
N_FPC_PER_GROUP = 3

# =========================================================
# 2. 读取数据
# =========================================================
df = pd.read_csv(INPUT_FILE)

print("Input shape:", df.shape)
print(df.head())

required_cols = ["sample_id", "action_id"]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# =========================================================
# 3. 自动从宽表列名解析 group
#    例如：
#    sensor5_gyro_y_coef_8
#    -> group_key = sensor5__gyro__y
# =========================================================
meta_cols = ["sample_id", "action_id"]

# 匹配类似 sensor5_gyro_y_coef_8
pattern = re.compile(r"^(sensor\d+)_([A-Za-z0-9]+)_([A-Za-z0-9]+)_coef_(\d+)$")

group_to_cols = {}
unmatched_cols = []

for c in df.columns:
    if c in meta_cols:
        continue
    m = pattern.match(c)
    if m:
        sensor, measure, axis, coef_idx = m.groups()
        group_key = f"{sensor}__{measure}__{axis}"
        group_to_cols.setdefault(group_key, []).append((int(coef_idx), c))
    else:
        unmatched_cols.append(c)

if len(group_to_cols) == 0:
    raise ValueError(
        "No feature columns matched expected pattern like "
        "'sensor5_gyro_y_coef_8'. Please check your column names."
    )

print(f"\nMatched group count: {len(group_to_cols)}")
print("Example groups:", list(group_to_cols.keys())[:10])

if unmatched_cols:
    print(f"\nWarning: {len(unmatched_cols)} columns were not matched and will be ignored.")
    print("First 20 unmatched columns:", unmatched_cols[:20])

# 每个 group 内按 coef 序号排序
for g in group_to_cols:
    group_to_cols[g] = [col for _, col in sorted(group_to_cols[g], key=lambda x: x[0])]

# =========================================================
# 4. 对每个 group 做 FPCA
#    注意：这里每一行是一个 sample，该 group 的多个 coef 是函数系数
# =========================================================
base_df = df[meta_cols].copy()
group_info_records = []
model_dict = {}

for group_key, cols in group_to_cols.items():
    X = (
        df[cols]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )

    n_samples, n_coef = X.shape
    n_comp = min(N_FPC_PER_GROUP, n_samples, n_coef)

    if n_comp < 1:
        print(f"Skip group {group_key}: n_comp < 1")
        continue

    basis = FourierBasis(domain_range=(0.0, 1.0), n_basis=n_coef)
    fd = FDataBasis(basis=basis, coefficients=X)

    fpca = FPCA(n_components=n_comp)
    scores = fpca.fit_transform(fd)

    score_cols = [f"{group_key}__FPC{i+1}" for i in range(n_comp)]
    score_df = pd.DataFrame(scores, columns=score_cols)

    base_df = pd.concat([base_df, score_df], axis=1)

    if hasattr(fpca, "explained_variance_ratio_"):
        explained = np.asarray(fpca.explained_variance_ratio_, dtype=float)
    elif hasattr(fpca, "explained_variance_"):
        exv = np.asarray(fpca.explained_variance_, dtype=float)
        explained = exv / exv.sum() if exv.sum() > 0 else np.full_like(exv, np.nan)
    else:
        explained = np.full(n_comp, np.nan)

    parts = group_key.split("__")
    sensor = parts[0] if len(parts) > 0 else "UNKNOWN"
    measure = parts[1] if len(parts) > 1 else "UNKNOWN"
    axis = parts[2] if len(parts) > 2 else "UNKNOWN"

    for i, sc in enumerate(score_cols):
        group_info_records.append({
            "group_name": group_key,
            "sensor": sensor,
            "measurement": measure,
            "axis": axis,
            "feature_name": sc,
            "fpc_index": i + 1,
            "group_basis_count": n_coef,
            "explained_variance_ratio": explained[i] if i < len(explained) else np.nan
        })

    model_dict[group_key] = {
        "fpca_model": fpca,
        "basis": basis,
        "original_coef_cols": cols,
        "score_cols": score_cols
    }

    print(f"Done {group_key}: {n_coef} coeffs -> {n_comp} FPCs")

# =========================================================
# 5. 保存
# =========================================================
feature_cols_out = [c for c in base_df.columns if c not in meta_cols]
base_df[feature_cols_out] = base_df[feature_cols_out].replace([np.inf, -np.inf], np.nan).fillna(0.0)

group_info_df = pd.DataFrame(group_info_records)

print("\nOutput score shape:", base_df.shape)
print(base_df.head())

print("\nGroup info preview:")
print(group_info_df.head())

base_df.to_csv(OUTPUT_SCORE_FILE, index=False, encoding="utf-8-sig")
group_info_df.to_csv(OUTPUT_GROUPINFO_FILE, index=False, encoding="utf-8-sig")

with open(OUTPUT_MODEL_FILE, "wb") as f:
    pickle.dump({
        "models": model_dict,
        "n_fpc_per_group": N_FPC_PER_GROUP,
        "column_pattern": r"^(sensor\d+)_([A-Za-z0-9]+)_([A-Za-z0-9]+)_coef_(\d+)$"
    }, f)

print("\nSaved:")
print(OUTPUT_SCORE_FILE)
print(OUTPUT_GROUPINFO_FILE)
print(OUTPUT_MODEL_FILE)
