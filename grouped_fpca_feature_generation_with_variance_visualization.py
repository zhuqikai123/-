from pathlib import Path
import re
import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt

try:
    from skfda.representation.basis import FourierBasis, FDataBasis
    from skfda.preprocessing.dim_reduction import FPCA
except Exception as e:
    raise ImportError("Please install scikit-fda first: pip install scikit-fda") from e

# =========================================================
# 1. Paths
# =========================================================
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
DATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "fourier_coefficients_allsensors_bychannel.csv"

OUTPUT_SCORE_FILE = DATA_DIR / "grouped_fpca_scores_by_sensor_channel.csv"
OUTPUT_GROUPINFO_FILE = DATA_DIR / "grouped_fpca_group_info.csv"
OUTPUT_MODEL_FILE = DATA_DIR / "grouped_fpca_models_by_sensor_channel.pkl"

OUTPUT_EVR_LONG_FILE = DATA_DIR / "grouped_fpca_explained_variance_long.csv"
OUTPUT_EVR_PLOT = DATA_DIR / "grouped_fpca_explained_variance_ratio_by_group.png"
OUTPUT_CUMVAR_PLOT = DATA_DIR / "grouped_fpca_cumulative_explained_variance_by_group.png"
OUTPUT_FPC1_BAR_PLOT = DATA_DIR / "grouped_fpca_fpc1_explained_variance_bar.png"
OUTPUT_CUMVAR_HEATMAP = DATA_DIR / "grouped_fpca_cumulative_explained_variance_heatmap.png"

# Number of FPCs kept in each group
N_FPC_PER_GROUP = 3

# =========================================================
# 2. Load data
# =========================================================
df = pd.read_csv(INPUT_FILE)

print("Input shape:", df.shape)
print(df.head())

required_cols = ["sample_id", "action_id"]
missing_cols = [c for c in required_cols if c not in df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# =========================================================
# 3. Parse groups from wide-format coefficient names
#    Example:
#    sensor5_gyro_y_coef_8
#    -> group_key = sensor5__gyro__y
# =========================================================
meta_cols = ["sample_id", "action_id"]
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
        "No feature columns matched the expected pattern like "
        "'sensor5_gyro_y_coef_8'. Please check your column names."
    )

print(f"\nMatched group count: {len(group_to_cols)}")
print("Example groups:", list(group_to_cols.keys())[:10])

if unmatched_cols:
    print(f"\nWarning: {len(unmatched_cols)} columns were not matched and will be ignored.")
    print("First 20 unmatched columns:", unmatched_cols[:20])

for g in group_to_cols:
    group_to_cols[g] = [col for _, col in sorted(group_to_cols[g], key=lambda x: x[0])]

# =========================================================
# 4. Group-wise FPCA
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

    cumulative = np.cumsum(np.nan_to_num(explained, nan=0.0))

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
            "explained_variance_ratio": explained[i] if i < len(explained) else np.nan,
            "cumulative_explained_variance": cumulative[i] if i < len(cumulative) else np.nan
        })

    model_dict[group_key] = {
        "fpca_model": fpca,
        "basis": basis,
        "original_coef_cols": cols,
        "score_cols": score_cols,
        "explained_variance_ratio": explained,
        "cumulative_explained_variance": cumulative
    }

    print(f"Done {group_key}: {n_coef} coeffs -> {n_comp} FPCs")

# =========================================================
# 5. Save scores / metadata / models
# =========================================================
feature_cols_out = [c for c in base_df.columns if c not in meta_cols]
print(f"\nOutput feature count: {len(feature_cols_out)}")

groupinfo_df = pd.DataFrame(group_info_records)
groupinfo_df = groupinfo_df.sort_values(["group_name", "fpc_index"]).reset_index(drop=True)

base_df.to_csv(OUTPUT_SCORE_FILE, index=False, encoding="utf-8-sig")
groupinfo_df.to_csv(OUTPUT_GROUPINFO_FILE, index=False, encoding="utf-8-sig")

with open(OUTPUT_MODEL_FILE, "wb") as f:
    pickle.dump(model_dict, f)

# =========================================================
# 6. Explained variance visualizations
# =========================================================
groupinfo_df.to_csv(OUTPUT_EVR_LONG_FILE, index=False, encoding="utf-8-sig")

def clean_group_label(x):
    return str(x).replace("__", "_")

plot_df = groupinfo_df.copy()
plot_df["group_label"] = plot_df["group_name"].apply(clean_group_label)

# 6.1 explained variance ratio line plot
plt.figure(figsize=(12, 8))
for g, sub in plot_df.groupby("group_label"):
    sub = sub.sort_values("fpc_index")
    plt.plot(
        sub["fpc_index"].to_numpy(),
        sub["explained_variance_ratio"].to_numpy(),
        marker="o",
        linewidth=1.5,
        alpha=0.8,
        label=g
    )
plt.xlabel("FPC index")
plt.ylabel("Explained variance ratio")
plt.title("Grouped FPCA Explained Variance Ratio by Group")
plt.xticks(sorted(plot_df["fpc_index"].unique()))
if plot_df["group_label"].nunique() <= 15:
    plt.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(OUTPUT_EVR_PLOT, dpi=300, bbox_inches="tight")
plt.close()

# 6.2 cumulative explained variance line plot
plt.figure(figsize=(12, 8))
for g, sub in plot_df.groupby("group_label"):
    sub = sub.sort_values("fpc_index")
    plt.plot(
        sub["fpc_index"].to_numpy(),
        sub["cumulative_explained_variance"].to_numpy(),
        marker="o",
        linewidth=1.5,
        alpha=0.8,
        label=g
    )
plt.xlabel("FPC index")
plt.ylabel("Cumulative explained variance")
plt.title("Grouped FPCA Cumulative Explained Variance by Group")
plt.xticks(sorted(plot_df["fpc_index"].unique()))
plt.ylim(0, 1.05)
if plot_df["group_label"].nunique() <= 15:
    plt.legend(fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(OUTPUT_CUMVAR_PLOT, dpi=300, bbox_inches="tight")
plt.close()

# 6.3 FPC1 explained variance ratio bar plot
fpc1_df = (
    plot_df[plot_df["fpc_index"] == 1]
    .sort_values("explained_variance_ratio", ascending=False)
    .reset_index(drop=True)
)

if len(fpc1_df) > 0:
    plt.figure(figsize=(12, max(6, 0.4 * len(fpc1_df))))
    plt.barh(
        fpc1_df["group_label"][::-1],
        fpc1_df["explained_variance_ratio"][::-1]
    )
    plt.xlabel("Explained variance ratio")
    plt.ylabel("Group")
    plt.title("FPC1 Explained Variance Ratio by Group")
    plt.tight_layout()
    plt.savefig(OUTPUT_FPC1_BAR_PLOT, dpi=300, bbox_inches="tight")
    plt.close()

# 6.4 cumulative explained variance heatmap
heatmap_df = (
    plot_df.pivot_table(
        index="group_label",
        columns="fpc_index",
        values="cumulative_explained_variance",
        aggfunc="first"
    )
    .sort_index()
)

if heatmap_df.shape[0] > 0 and heatmap_df.shape[1] > 0:
    fig, ax = plt.subplots(figsize=(10, max(6, 0.4 * heatmap_df.shape[0])))
    im = ax.imshow(heatmap_df.to_numpy(), aspect="auto", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Cumulative explained variance")

    ax.set_xticks(np.arange(heatmap_df.shape[1]))
    ax.set_yticks(np.arange(heatmap_df.shape[0]))
    ax.set_xticklabels([f"FPC{c}" for c in heatmap_df.columns])
    ax.set_yticklabels(heatmap_df.index)

    ax.set_xlabel("FPC index")
    ax.set_ylabel("Group")
    ax.set_title("Grouped FPCA Cumulative Explained Variance Heatmap")

    values = heatmap_df.to_numpy()
    threshold = np.nanmax(values) / 2.0 if np.isfinite(values).any() else 0.5
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            if np.isnan(val):
                text_val = "NA"
                color = "black"
            else:
                text_val = f"{val:.2f}"
                color = "white" if val > threshold else "black"
            ax.text(j, i, text_val, ha="center", va="center", color=color, fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_CUMVAR_HEATMAP, dpi=300, bbox_inches="tight")
    plt.close()

print("\nSaved:")
print(OUTPUT_SCORE_FILE)
print(OUTPUT_GROUPINFO_FILE)
print(OUTPUT_MODEL_FILE)
print(OUTPUT_EVR_LONG_FILE)
print(OUTPUT_EVR_PLOT)
print(OUTPUT_CUMVAR_PLOT)
print(OUTPUT_FPC1_BAR_PLOT)
print(OUTPUT_CUMVAR_HEATMAP)
