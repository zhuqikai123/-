from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= 1. 读取数据 =========
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
signals = pd.read_csv(DATA_DIR / "signals_long.csv")

# ========= 2. 参数 =========
sensor_id = 4
channel = "acc_z"

# 周期搜索范围（按采样点）
min_lag = 10
max_lag = 80

# 判定阈值
acf_threshold = 0.35
std_threshold = 180

action_map = {
    1: "Rest Standing",
    2: "Rest Sitting",
    3: "Rest Lying",
    4: "Walk Forward",
    5: "Walk Left Circle",
    6: "Walk Right Circle",
    7: "Turn Left",
    8: "Turn Right",
    9: "Go Upstairs",
    10: "Go Downstairs",
    11: "Jog",
    12: "Jump",
    13: "Push Wheelchair"
}

# ========= 3. 自相关评分函数 =========
def autocorr_score(x, min_lag=10, max_lag=80):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]

    if len(x) < max_lag + 5:
        return np.nan, np.nan

    x = x - np.mean(x)
    s = np.std(x)
    if s < 1e-8:
        return 0.0, np.nan

    x = x / s

    acfs = []
    lags = range(min_lag, max_lag + 1)

    for lag in lags:
        a = x[:-lag]
        b = x[lag:]
        if len(a) < 5:
            acfs.append(np.nan)
        else:
            acfs.append(np.corrcoef(a, b)[0, 1])

    acfs = np.array(acfs, dtype=float)
    if np.all(np.isnan(acfs)):
        return np.nan, np.nan

    idx = np.nanargmax(acfs)
    return float(acfs[idx]), int(list(lags)[idx])

# ========= 4. 逐 sample 计算 =========
df = signals[signals["sensor_id"] == sensor_id].copy()
df = df[df[channel].notna()].copy()

rows = []

for (action_id, sample_id), g in df.groupby(["action_id", "sample_id"]):
    g = g.sort_values("time_index")
    x = g[channel].to_numpy()

    acf_score, best_lag = autocorr_score(x, min_lag=min_lag, max_lag=max_lag)
    std_value = float(np.nanstd(x))

    keep_sample = (
        pd.notna(acf_score) and
        acf_score >= acf_threshold and
        std_value >= std_threshold
    )

    rows.append({
        "action_id": action_id,
        "action_name": action_map.get(action_id, f"A{action_id}"),
        "action_label": f"A{action_id}",
        "sample_id": sample_id,
        "acf_score": acf_score,
        "best_lag": best_lag,
        "std_value": std_value,
        "keep_sample": keep_sample,
        "n_points": len(x),
    })

sample_scores = pd.DataFrame(rows)

# ========= 5. 按动作汇总 =========
action_summary = (
    sample_scores
    .groupby(["action_id", "action_name", "action_label"], as_index=False)
    .agg(
        mean_acf=("acf_score", "mean"),
        median_acf=("acf_score", "median"),
        mean_std=("std_value", "mean"),
        median_std=("std_value", "median"),
        keep_ratio=("keep_sample", "mean"),
        n_samples=("sample_id", "count")
    )
)

action_summary["keep_action"] = action_summary["keep_ratio"] >= 0.5

action_summary = action_summary.sort_values(
    ["keep_action", "keep_ratio", "mean_acf", "mean_std"],
    ascending=[False, False, False, False]
)

# ========= 6. 输出结果 =========
keep_actions = action_summary[action_summary["keep_action"]].copy()
drop_actions = action_summary[~action_summary["keep_action"]].copy()

print("\n=== 每个动作的汇总结果 ===")
print(action_summary.to_string(index=False))

print("\n=== 建议保留的动作 ===")
print(keep_actions[[
    "action_id", "action_name", "mean_acf", "mean_std", "keep_ratio", "n_samples"
]].to_string(index=False))

print("\n=== 建议剔除的动作 ===")
print(drop_actions[[
    "action_id", "action_name", "mean_acf", "mean_std", "keep_ratio", "n_samples"
]].to_string(index=False))

# ========= 7. 保存结果 =========
OUT_DIR = DATA_DIR / "periodicity_results_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sample_scores.to_csv(OUT_DIR / "sample_periodicity_scores_v2.csv", index=False, encoding="utf-8-sig")
action_summary.to_csv(OUT_DIR / "action_periodicity_summary_v2.csv", index=False, encoding="utf-8-sig")

print(f"\n结果已保存到: {OUT_DIR}")

# ========= 8. 统一绘图风格 =========
plt.style.use("default")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.size"] = 11
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["xtick.labelsize"] = 10
plt.rcParams["ytick.labelsize"] = 10
plt.rcParams["legend.fontsize"] = 10

plot_df = sample_scores.dropna(subset=["acf_score", "std_value"]).copy()
rng = np.random.default_rng(42)

# ========= 9. 可视化 1：ACF 箱型图（按 median_acf 排序） =========
acf_order_df = (
    plot_df.groupby(["action_id", "action_label"], as_index=False)
    .agg(
        median_acf=("acf_score", "median"),
        n_samples=("sample_id", "count")
    )
    .sort_values("median_acf", ascending=False)
)

acf_order = acf_order_df["action_label"].tolist()

fig, ax = plt.subplots(figsize=(15, 7))

acf_data = [
    plot_df.loc[plot_df["action_label"] == label, "acf_score"].values
    for label in acf_order
]

bp = ax.boxplot(
    acf_data,
    tick_labels=acf_order,
    patch_artist=True,
    showfliers=False,
    widths=0.6,
    medianprops=dict(color="black", linewidth=2),
    boxprops=dict(linewidth=1.2),
    whiskerprops=dict(linewidth=1.2),
    capprops=dict(linewidth=1.2)
)

for box in bp["boxes"]:
    box.set_facecolor("#D9E6F2")
    box.set_alpha(0.9)

for i, label in enumerate(acf_order, start=1):
    y = plot_df.loc[plot_df["action_label"] == label, "acf_score"].values
    x = rng.normal(i, 0.06, size=len(y))
    ax.scatter(x, y, alpha=0.45, s=18)

ax.axhline(
    acf_threshold,
    linestyle="--",
    linewidth=1.8,
    color="red",
    label=f"Threshold = {acf_threshold:.2f}"
)

ax.text(
    0.5, acf_threshold + 0.015,
    "Periodic region",
    color="red",
    fontsize=10,
    va="bottom"
)

for i, row in enumerate(acf_order_df.itertuples(index=False), start=1):
    ax.text(i, -0.08, f"n={row.n_samples}", ha="center", va="top", fontsize=9)

ax.set_title(f"Distribution of Maximum Autocorrelation by Action\nSensor {sensor_id} | {channel}")
ax.set_xlabel("Action ID")
ax.set_ylabel("Maximum Autocorrelation")
ax.set_ylim(bottom=-0.12)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig(OUT_DIR / f"acf_boxplot_sensor{sensor_id}_{channel}.png", bbox_inches="tight")
plt.show()

# ========= 10. 可视化 2：STD 箱型图（按 median_std 排序） =========
std_order_df = (
    plot_df.groupby(["action_id", "action_label"], as_index=False)
    .agg(
        median_std=("std_value", "median"),
        n_samples=("sample_id", "count")
    )
    .sort_values("median_std", ascending=False)
)

std_order = std_order_df["action_label"].tolist()

fig, ax = plt.subplots(figsize=(15, 7))

std_data = [
    plot_df.loc[plot_df["action_label"] == label, "std_value"].values
    for label in std_order
]

bp = ax.boxplot(
    std_data,
    tick_labels=std_order,
    patch_artist=True,
    showfliers=False,
    widths=0.6,
    medianprops=dict(color="black", linewidth=2),
    boxprops=dict(linewidth=1.2),
    whiskerprops=dict(linewidth=1.2),
    capprops=dict(linewidth=1.2)
)

for box in bp["boxes"]:
    box.set_facecolor("#F2D9D9")
    box.set_alpha(0.9)

for i, label in enumerate(std_order, start=1):
    y = plot_df.loc[plot_df["action_label"] == label, "std_value"].values
    x = rng.normal(i, 0.06, size=len(y))
    ax.scatter(x, y, alpha=0.45, s=18)

ax.axhline(
    std_threshold,
    linestyle="--",
    linewidth=1.8,
    color="red",
    label=f"Threshold = {std_threshold:.0f}"
)

ax.text(
    0.5, std_threshold + 5,
    "Amplitude-qualified region",
    color="red",
    fontsize=10,
    va="bottom"
)

ymin = min(plot_df["std_value"].min(), std_threshold) - 30
ymax = max(plot_df["std_value"].max(), std_threshold) + 30
ax.set_ylim(ymin, ymax)

for i, row in enumerate(std_order_df.itertuples(index=False), start=1):
    ax.text(i, ymin + 5, f"n={row.n_samples}", ha="center", va="bottom", fontsize=9)

ax.set_title(f"Distribution of Signal Amplitude by Action\nSensor {sensor_id} | {channel}")
ax.set_xlabel("Action ID")
ax.set_ylabel("Standard Deviation")
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig(OUT_DIR / f"std_boxplot_sensor{sensor_id}_{channel}.png", bbox_inches="tight")
plt.show()

# ========= 11. 可视化 3：keep_ratio 条形图 =========
keep_plot = action_summary.copy()
keep_plot = keep_plot.sort_values("keep_ratio", ascending=False)

fig, ax = plt.subplots(figsize=(14, 6))

bars = ax.bar(
    keep_plot["action_label"],
    keep_plot["keep_ratio"],
    alpha=0.85
)

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1.8,
    color="red",
    label="Keep threshold = 0.50"
)

for bar, row in zip(bars, keep_plot.itertuples(index=False)):
    h = bar.get_height()
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        h + 0.02,
        f"{h:.2f}\n(n={row.n_samples})",
        ha="center",
        va="bottom",
        fontsize=9
    )

ax.set_title(f"Proportion of Periodic Samples by Action\nSensor {sensor_id} | {channel}")
ax.set_xlabel("Action ID")
ax.set_ylabel("Keep Ratio")
ax.set_ylim(0, 1.08)
ax.tick_params(axis="x", rotation=0)
ax.grid(axis="y", alpha=0.25)
ax.legend(frameon=False)

plt.tight_layout()
plt.savefig(OUT_DIR / f"keep_ratio_bar_sensor{sensor_id}_{channel}.png", bbox_inches="tight")
plt.show()

# ========= 12. 输出动作编号对照表 =========
print("\n=== Action ID Mapping ===")
for aid in sorted(action_map):
    print(f"A{aid}: {action_map[aid]}")

print("\n图像已保存：")
print(OUT_DIR / f"acf_boxplot_sensor{sensor_id}_{channel}.png")
print(OUT_DIR / f"std_boxplot_sensor{sensor_id}_{channel}.png")
print(OUT_DIR / f"keep_ratio_bar_sensor{sensor_id}_{channel}.png")
