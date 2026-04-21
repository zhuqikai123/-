from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# 1. 路径
# =========================================================
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
INPUT_FILE = DATA_DIR / "signals_long.csv"

OUTPUT_PERIOD_FILE = DATA_DIR / "period_data_allsensors_fourier.csv"
OUTPUT_SUMMARY_FILE = DATA_DIR / "period_start_summary_fourier.csv"
OUTPUT_PLOT_FILE = DATA_DIR / "period_check_fourier.png"
OUTPUT_REF_BASIS_FILE = DATA_DIR / "period_reference_basis_curve.csv"

# =========================================================
# 2. 读取数据
# =========================================================
df = pd.read_csv(INPUT_FILE)

print("Original shape:", df.shape)
print("Columns:", df.columns.tolist())

# =========================================================
# 3. 参数设置
# =========================================================
keep_actions = [4, 5, 6, 8, 9, 13]

action_map = {
    4: "Walk Forward",
    5: "Walk Left Circle",
    6: "Walk Right Circle",
    8: "Turn Right",
    9: "Go Upstairs",
    13: "Push Wheelchair"
}

REFERENCE_SENSOR_ID = 4
REFERENCE_CHANNEL = "acc_z"

# 论文设定：30Hz * 1.5s = 45
PERIOD_LEN = 45

# 与验证周期统一：4 对谐波 = 9 个基函数
K = 4
N_BASIS = 2 * K + 1   # 9
DENSE_GRID_FACTOR = 20

# =========================================================
# 4. 过滤数据
# =========================================================
df = df[df["action_id"].isin(keep_actions)].copy()
df = df.sort_values(["action_id", "sample_id", "sensor_id", "time_index"]).reset_index(drop=True)

print("Filtered shape:", df.shape)

# =========================================================
# 5. Fourier：先拟合基函数，再在基函数上截取周期
# =========================================================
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
        amps[0] = 0.0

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


def fit_fourier(y, omega, K=4):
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


def eval_fourier_derivative(t, coeffs, omega, K=4):
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t, dtype=float)

    idx = 1
    for k in range(1, K + 1):
        a_k = coeffs[idx]
        b_k = coeffs[idx + 1]
        out += a_k * k * omega * np.cos(k * omega * t) - b_k * k * omega * np.sin(k * omega * t)
        idx += 2
    return out


def find_cycle_start_on_basis_curve(y, period_len=45, K=4):
    """
    先拟合 Fourier 基函数曲线；
    再在拟合曲线的极小值点里选周期起点；
    周期定义和截取都建立在基函数曲线上。
    """
    y = np.asarray(y, dtype=float)
    n = len(y)

    if n < period_len + 5:
        return None

    omega = estimate_omega(y, period_len=period_len)
    if omega is None:
        return None

    coeffs = fit_fourier(y, omega, K=K)

    dense_t = np.linspace(0, n - 1, num=max(2000, n * DENSE_GRID_FACTOR))
    dense_y = eval_fourier(dense_t, coeffs, omega, K=K)
    dense_dy = eval_fourier_derivative(dense_t, coeffs, omega, K=K)

    sign = np.sign(dense_dy)
    sign[sign == 0] = 1
    change_idx = np.where(np.diff(sign) != 0)[0]

    if len(change_idx) == 0:
        t_star = dense_t[int(np.argmin(dense_y))]
    else:
        zero_candidates = []
        for i in change_idx:
            t1, t2 = dense_t[i], dense_t[i + 1]
            d1, d2 = dense_dy[i], dense_dy[i + 1]

            if d2 == d1:
                tz = (t1 + t2) / 2.0
            else:
                tz = t1 - d1 * (t2 - t1) / (d2 - d1)

            zero_candidates.append(tz)

        zero_candidates = np.asarray(zero_candidates, dtype=float)
        f_at_zero = eval_fourier(zero_candidates, coeffs, omega, K=K)
        t_star = zero_candidates[int(np.argmin(f_at_zero))]

    start_idx = int(np.round(t_star))
    start_idx = max(0, min(start_idx, n - period_len))
    end_idx = start_idx + period_len - 1

    t_int = np.arange(n, dtype=float)
    y_fit_int = eval_fourier(t_int, coeffs, omega, K=K)

    # 在基函数曲线上截取周期
    basis_period = y_fit_int[start_idx:start_idx + period_len]

    if len(basis_period) != period_len:
        return None

    return {
        "start_idx": int(start_idx),
        "end_idx": int(end_idx),
        "omega": float(omega),
        "coeffs": coeffs,
        "t_int": t_int,
        "y_fit_int": y_fit_int,
        "dense_t": dense_t,
        "dense_y": dense_y,
        "basis_period": basis_period
    }


# =========================================================
# 6. 参考通道上逐 sample 找周期起点
# =========================================================
ref_df = df[df["sensor_id"] == REFERENCE_SENSOR_ID].copy()

if REFERENCE_CHANNEL not in ref_df.columns:
    raise ValueError(f"Column not found: {REFERENCE_CHANNEL}")

ref_df = ref_df[["sample_id", "action_id", "time_index", REFERENCE_CHANNEL]].copy()
ref_df = ref_df.rename(columns={REFERENCE_CHANNEL: "value"})
ref_df = ref_df.dropna(subset=["value"])
ref_df = ref_df.sort_values(["action_id", "sample_id", "time_index"]).reset_index(drop=True)

summary_rows = []
fit_cache = {}

for sample_id, g in ref_df.groupby("sample_id"):
    g = g.sort_values("time_index").reset_index(drop=True)

    x = g["value"].to_numpy(dtype=float)
    action_id = int(g["action_id"].iloc[0])

    res = find_cycle_start_on_basis_curve(
        x,
        period_len=PERIOD_LEN,
        K=K
    )

    if res is None:
        keep_flag = False
        start_idx = np.nan
        end_idx = np.nan
        omega = np.nan
    else:
        keep_flag = True
        start_idx = res["start_idx"]
        end_idx = res["end_idx"]
        omega = res["omega"]
        fit_cache[sample_id] = res

    summary_rows.append({
        "sample_id": sample_id,
        "action_id": action_id,
        "action_name": action_map.get(action_id, f"A{action_id}"),
        "sensor_id_ref": REFERENCE_SENSOR_ID,
        "channel_ref": REFERENCE_CHANNEL,
        "period_len": PERIOD_LEN,
        "K": K,
        "n_basis": N_BASIS,
        "omega": omega,
        "start_idx_row": start_idx,
        "end_idx_row": end_idx,
        "n_points_ref": len(g),
        "keep_sample": keep_flag
    })

summary_df = pd.DataFrame(summary_rows)
summary_keep = summary_df[summary_df["keep_sample"] == True].copy()

print("\nSummary preview:")
print(summary_df.head())
print("\nKept samples:", summary_keep.shape[0])

# =========================================================
# 7. 用基函数起点截取所有传感器原始数据
#    同时单独保存参考通道的“基函数周期”
# =========================================================
channel_cols = [c for c in ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y"] if c in df.columns]

if len(channel_cols) == 0:
    raise ValueError("No sensor channels found.")

period_rows = []
basis_rows = []

for _, row in summary_keep.iterrows():
    sample_id = row["sample_id"]
    start_idx = int(row["start_idx_row"])
    end_idx = int(row["end_idx_row"])
    action_id = int(row["action_id"])

    sample_all = df[df["sample_id"] == sample_id].copy()

    for sensor_id, gs in sample_all.groupby("sensor_id"):
        gs = gs.sort_values("time_index").reset_index(drop=True)

        if end_idx >= len(gs):
            continue

        cut = gs.iloc[start_idx:end_idx + 1].copy()
        cut["period_index"] = np.arange(1, len(cut) + 1)
        cut["period_len"] = PERIOD_LEN
        cut["start_idx_row"] = start_idx
        cut["end_idx_row"] = end_idx
        cut["sensor_id_ref"] = REFERENCE_SENSOR_ID
        cut["channel_ref"] = REFERENCE_CHANNEL
        cut["K"] = K
        cut["n_basis"] = N_BASIS

        keep_cols = [
            "sample_id", "action_id", "sensor_id", "time_index"
        ] + channel_cols + [
            "period_index", "period_len",
            "start_idx_row", "end_idx_row",
            "sensor_id_ref", "channel_ref",
            "K", "n_basis"
        ]

        keep_cols = [c for c in keep_cols if c in cut.columns]
        period_rows.append(cut[keep_cols])

    # 单独保存“基函数曲线上的45点周期”
    res = fit_cache.get(sample_id)
    if res is not None:
        g = ref_df[ref_df["sample_id"] == sample_id].sort_values("time_index").reset_index(drop=True)
        basis_period = res["basis_period"]
        time_slice = g.loc[start_idx:end_idx, "time_index"].to_numpy()

        basis_rows.append(pd.DataFrame({
            "sample_id": sample_id,
            "action_id": action_id,
            "action_name": action_map.get(action_id, f"A{action_id}"),
            "sensor_id_ref": REFERENCE_SENSOR_ID,
            "channel_ref": REFERENCE_CHANNEL,
            "period_index": np.arange(1, PERIOD_LEN + 1),
            "time_index": time_slice,
            "basis_curve_value": basis_period,
            "start_idx_row": start_idx,
            "end_idx_row": end_idx,
            "period_len": PERIOD_LEN,
            "K": K,
            "n_basis": N_BASIS,
            "omega": res["omega"]
        }))

if len(period_rows) == 0:
    raise ValueError("No valid periods extracted.")

period_df = pd.concat(period_rows, axis=0, ignore_index=True)
basis_df = pd.concat(basis_rows, axis=0, ignore_index=True) if basis_rows else pd.DataFrame()

print("\nExtracted raw period preview:")
print(period_df.head())
print("\nExtracted raw shape:", period_df.shape)

if not basis_df.empty:
    print("\nExtracted basis period preview:")
    print(basis_df.head())

# =========================================================
# 8. 保存
# =========================================================
summary_df.to_csv(OUTPUT_SUMMARY_FILE, index=False, encoding="utf-8-sig")
period_df.to_csv(OUTPUT_PERIOD_FILE, index=False, encoding="utf-8-sig")
if not basis_df.empty:
    basis_df.to_csv(OUTPUT_REF_BASIS_FILE, index=False, encoding="utf-8-sig")

print("\nSaved files:")
print(OUTPUT_SUMMARY_FILE)
print(OUTPUT_PERIOD_FILE)
if not basis_df.empty:
    print(OUTPUT_REF_BASIS_FILE)

# =========================================================
# 9. 检查图：原始信号 + Fourier基函数拟合 + 基函数周期提取区间
# =========================================================
if not summary_keep.empty:
    actions = sorted(summary_keep["action_id"].unique())
    n_actions = len(actions)

    ncols = 3
    nrows = int(np.ceil(n_actions / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(18, 4.5 * nrows))
    axes = np.array(axes).reshape(-1)

    for i, action_id in enumerate(actions):
        ax = axes[i]

        sub_sum = summary_keep[summary_keep["action_id"] == action_id].copy()
        if sub_sum.empty:
            ax.axis("off")
            continue

        one = sub_sum.iloc[0]
        sample_id = one["sample_id"]
        start_idx = int(one["start_idx_row"])
        end_idx = int(one["end_idx_row"])

        g = ref_df[ref_df["sample_id"] == sample_id].copy()
        g = g.sort_values("time_index").reset_index(drop=True)
        y = g["value"].to_numpy(dtype=float)

        res = fit_cache.get(sample_id, None)
        if res is None:
            ax.plot(g["time_index"], y, linewidth=1.5)
            ax.set_title(f"A{action_id}: {action_map.get(action_id, '')}\n{sample_id}\n(no fit)")
        else:
            y_fit = res["y_fit_int"]
            dense_t = res["dense_t"]
            dense_y = res["dense_y"]

            ax.scatter(g["time_index"], y, s=10, alpha=0.6, label="Raw signal")
            ax.plot(dense_t, dense_y, linewidth=2, label="4-term Fourier fit")
            ax.axvspan(
                g.loc[start_idx, "time_index"],
                g.loc[end_idx, "time_index"],
                alpha=0.2,
                color="red",
                label="Extracted 45-point period"
            )
            ax.scatter(
                g.loc[start_idx, "time_index"],
                y_fit[start_idx],
                s=40,
                label="Start point"
            )

            ax.set_title(
                f"A{action_id}: {action_map.get(action_id, '')}\n"
                f"{sample_id}\n"
                f"len={PERIOD_LEN}, basis={N_BASIS}"
            )

        ax.set_xlabel("Time Index")
        ax.set_ylabel(REFERENCE_CHANNEL)

    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right")
    plt.tight_layout(rect=[0, 0, 0.95, 1])
    plt.savefig(OUTPUT_PLOT_FILE, dpi=300)
    plt.show()

    print("\nCheck plot saved:")
    print(OUTPUT_PLOT_FILE)
else:
    print("\nNo valid samples found.")
