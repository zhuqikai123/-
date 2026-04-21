from pathlib import Path
import pandas as pd

# ========= 1. 路径 =========
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
signals = pd.read_csv(DATA_DIR / "signals_long.csv")

# ========= 2. 保留你筛出来的周期动作 =========
keep_actions = [4, 5, 6, 8, 9, 11, 12, 13]

# ========= 3. 论文式周期起点参考信号 =========
# 这里请按你的数据确认：
# 左脚踝传感器编号（示例先用4）
LEFT_ANKLE_SENSOR_ID = 4

# 竖直方向加速度列名（示例先用acc_z）
VERTICAL_CHANNEL = "acc_z"

# ========= 4. 只保留：筛选动作 + 左脚踝 + 竖直加速度 =========
df_ref = signals[
    (signals["action_id"].isin(keep_actions)) &
    (signals["sensor_id"] == LEFT_ANKLE_SENSOR_ID)
].copy()

df_ref = df_ref[["sample_id", "action_id", "time_index", VERTICAL_CHANNEL]].copy()
df_ref = df_ref.rename(columns={VERTICAL_CHANNEL: "value"})
df_ref = df_ref[df_ref["value"].notna()].copy()
df_ref = df_ref.sort_values(["sample_id", "time_index"]).reset_index(drop=True)

# ========= 5. 保存：这是论文方法用的参考信号 =========
out_file = DATA_DIR / "signals_reference_leftankle_vertical.csv"
df_ref.to_csv(out_file, index=False, encoding="utf-8-sig")

print("已保存参考信号:", out_file)
print(df_ref.head())
