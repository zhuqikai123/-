from pathlib import Path
import numpy as np
import pandas as pd
import pickle

from skfda.representation.grid import FDataGrid
from skfda.representation.basis import FourierBasis
from skfda.preprocessing.smoothing import BasisSmoother

# =========================================================
# 1. 路径
# =========================================================
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
INPUT_FILE = DATA_DIR / "period_data_allsensors_fourier.csv"

OUTPUT_COEF_FILE = DATA_DIR / "fourier_coefficients_allsensors_bychannel.csv"
OUTPUT_META_FILE = DATA_DIR / "fourier_metadata_allsensors_bychannel.csv"
OUTPUT_FD_FILE = DATA_DIR / "fd_basis_objects_allsensors_by_channel.pkl"

# =========================================================
# 2. 读取数据
# =========================================================
df = pd.read_csv(INPUT_FILE)

print("Input shape:", df.shape)
print("Columns:", df.columns.tolist())

# =========================================================
# 3. 参数
# =========================================================
NBASIS = 9
TARGET_LEN = 45
CHANNEL_COLS = [c for c in ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y"] if c in df.columns]

if len(CHANNEL_COLS) == 0:
    raise ValueError("No valid sensor channels found.")

# =========================================================
# 4. 工具函数
# =========================================================
def resample_curve(y, target_len=45):
    y = np.asarray(y, dtype=float)
    if len(y) < 2:
        return None
    x_old = np.linspace(0, 1, len(y))
    x_new = np.linspace(0, 1, target_len)
    return np.interp(x_new, x_old, y)

# =========================================================
# 5. 逐通道构造 FDataBasis
# =========================================================
sample_info = (
    df[["sample_id", "action_id"]]
    .drop_duplicates()
    .sort_values(["action_id", "sample_id"])
    .reset_index(drop=True)
)
sample_order = sample_info["sample_id"].tolist()
grid_points = np.linspace(0, 1, TARGET_LEN)

basis = FourierBasis(domain_range=(0, 1), n_basis=NBASIS)
smoother = BasisSmoother(basis=basis, return_basis=True)

fd_basis_dict = {}
coef_rows = []
meta_rows = []

for sensor_id in sorted(df["sensor_id"].dropna().unique()):
    df_sensor = df[df["sensor_id"] == sensor_id].copy()

    for channel in CHANNEL_COLS:
        curves = []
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

            y_resampled = resample_curve(y, target_len=TARGET_LEN)
            if y_resampled is None:
                continue

            curves.append(y_resampled)
            valid_sample_ids.append(sid)
            valid_action_ids.append(int(g["action_id"].iloc[0]))

        if len(curves) == 0:
            print(f"Skip sensor {sensor_id}, channel {channel}: no valid samples")
            continue

        data_matrix = np.vstack(curves)

        fd_grid = FDataGrid(
            data_matrix=data_matrix,
            grid_points=grid_points,
            dataset_name=f"sensor{sensor_id}_{channel}"
        )

        fd_basis = smoother.fit_transform(fd_grid)
        coef = np.asarray(fd_basis.coefficients)

        key = f"sensor{sensor_id}_{channel}"
        fd_basis_dict[key] = {
            "fd_basis": fd_basis,
            "sample_ids": valid_sample_ids,
            "action_ids": valid_action_ids
        }

        coef_colnames = [f"{key}_coef_{i+1}" for i in range(coef.shape[1])]
        coef_df = pd.DataFrame(coef, columns=coef_colnames)
        coef_df.insert(0, "action_id", valid_action_ids)
        coef_df.insert(0, "sample_id", valid_sample_ids)
        coef_rows.append(coef_df)

        meta_rows.append(pd.DataFrame({
            "sample_id": valid_sample_ids,
            "action_id": valid_action_ids,
            "sensor_id": sensor_id,
            "channel": channel,
            "n_basis": coef.shape[1]
        }))

        print(f"Done: sensor {sensor_id}, channel {channel}, n_samples={coef.shape[0]}")

# =========================================================
# 6. 合并所有通道系数
# =========================================================
if len(coef_rows) == 0:
    raise ValueError("No valid Fourier coefficients generated.")

coef_merged = coef_rows[0].copy()
for tmp in coef_rows[1:]:
    coef_merged = coef_merged.merge(
        tmp,
        on=["sample_id", "action_id"],
        how="outer"
    )

meta_merged = pd.concat(meta_rows, axis=0, ignore_index=True)
coef_merged = coef_merged.sort_values(["action_id", "sample_id"]).reset_index(drop=True)

print("\nCoefficient preview:")
print(coef_merged.head())
print("\nCoefficient shape:", coef_merged.shape)

# =========================================================
# 7. 保存
# =========================================================
coef_merged.to_csv(OUTPUT_COEF_FILE, index=False, encoding="utf-8-sig")
meta_merged.to_csv(OUTPUT_META_FILE, index=False, encoding="utf-8-sig")

with open(OUTPUT_FD_FILE, "wb") as f:
    pickle.dump(fd_basis_dict, f)

print("\nSaved:")
print(OUTPUT_COEF_FILE)
print(OUTPUT_META_FILE)
print(OUTPUT_FD_FILE)
