from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ========= 1. 读取参考信号 =========
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
input_file = DATA_DIR / "signals_reference_leftankle_vertical.csv"
df_ref = pd.read_csv(input_file)

# ========= 2. 只保留筛选后的动作 =========
keep_actions = [4, 5, 6, 8, 9, 11, 12, 13]
df_ref = df_ref[df_ref["action_id"].isin(keep_actions)].copy()

# ========= 3. 参数 =========
F = 30
Tdata_sec = 1.5
PERIOD_LEN = int(F * Tdata_sec)   # 45
K = 4

action_map = {
    4: "Walk Forward",
    5: "Walk Left Circle",
    6: "Walk Right Circle",
    8: "Turn Right",
    9: "Go Upstairs",
    11: "Jog",
    12: "Jump",
    13: "Push Wheelchair"
}

# ========= 4. Fourier 拟合所需函数 =========
def estimate_omega(y, period_len=45):
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]

    if len(y) < 10:
        return None

    y0 = y - np.mean(y)
    omega_data = 2 * np.pi / period_len

    fft_vals = np.fft.rfft(y0)
    freqs = np.fft.rfftfreq(len(y0), d=1.0)
    amps = np.abs(fft_vals)

    if len(amps) > 0:
        amps[0] = 0.0  # 去直流

    if np.all(amps <= 0):
        return omega_data

    peak_idx = int(np.argmax(amps))
    freq_peak = freqs[peak_idx]
    omega_peak = 2 * np.pi * freq_peak

    if omega_peak <= 0:
        return omega_data

    ratio = omega_peak / omega_data
    n_ratio = max(1, int(np.round(ratio)))
    omega_func = omega_peak / n_ratio

    return float(omega_func)

def fit_fourier_4(y, omega, K=4):
    y = np.asarray(y, dtype=float)
    t = np.arange(len(y), dtype=float)

    X_cols = [np.ones_like(t)]
    for k in range(1, K + 1):
        X_cols.append(np.sin(k * omega * t))
        X_cols.append(np.cos(k * omega * t))

    X = np.column_stack(X_cols)
    coeffs, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coeffs

def eval_fourier(t, coeffs, omega, K=4):
    t = np.asarray(t, dtype=float)
    out = np.full_like(t, coeffs[0], dtype=float)

    idx = 1
    for k in range(1, K + 1):
        a_k = coeffs[idx]
        b_k = coeffs[idx + 1]
        out += a_k * np.sin(k * omega * t) + b_k * np.cos(k * omega * t)
        idx += 2

    return out

# ========= 5. 每个动作选一个样本并作图 =========
actions = sorted(df_ref["action_id"].dropna().unique())

fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()

for i, action_id in enumerate(actions):
    ax = axes[i]

    sub = df_ref[df_ref["action_id"] == action_id].copy()
    if sub.empty:
        ax.axis("off")
        continue

    # 每个动作取第一个样本
    sample_id = sub["sample_id"].drop_duplicates().iloc[0]
    g = sub[sub["sample_id"] == sample_id].sort_values("time_index").reset_index(drop=True)

    y = g["value"].to_numpy(dtype=float)
    y = np.where(np.isfinite(y), y, np.nan)

    valid_mask = np.isfinite(y)
    y_valid = y[valid_mask]

    if len(y_valid) < 10:
        ax.set_title(f"A{action_id}: {action_map.get(action_id, '')}\n(No valid data)")
        ax.scatter(g["time_index"], y, s=10, alpha=0.6)
        ax.set_xlabel("Time Index")
        ax.set_ylabel("value")
        continue

    omega = estimate_omega(y_valid, period_len=PERIOD_LEN)
    if omega is None:
        ax.set_title(f"A{action_id}: {action_map.get(action_id, '')}\n(No valid fit)")
        ax.scatter(g["time_index"], y, s=10, alpha=0.6)
        ax.set_xlabel("Time Index")
        ax.set_ylabel("value")
        continue

    coeffs = fit_fourier_4(y_valid, omega, K=K)
    t_valid = np.arange(len(y_valid), dtype=float)
    y_fit_valid = eval_fourier(t_valid, coeffs, omega, K=K)

    # 为了和原时间轴对齐，只画有效部分
    time_valid = g.loc[valid_mask, "time_index"].to_numpy()

    ax.scatter(g["time_index"], y, s=10, alpha=0.6, label="Raw")
    ax.plot(time_valid, y_fit_valid, linewidth=2, label="4-term Fourier fit")

    ax.set_title(f"A{action_id}: {action_map.get(action_id, '')}\n{sample_id}", fontsize=10)
    ax.set_xlabel("Time Index")
    ax.set_ylabel("value")

# 多余子图关闭
for j in range(len(actions), len(axes)):
    axes[j].axis("off")

# 总图例
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper right")

plt.tight_layout(rect=[0, 0, 0.95, 1])

# ========= 6. 保存 =========
save_path = DATA_DIR / "filtered_actions_fourier_fit_only.png"
plt.savefig(save_path, dpi=300)
plt.show()

print("已保存:", save_path)
