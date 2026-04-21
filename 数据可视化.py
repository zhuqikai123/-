from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
signals = pd.read_csv(DATA_DIR / "signals_long.csv")

sensor_id = 4
channel = "acc_z"
random_state = 42
max_points = 200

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

df = signals[signals["sensor_id"] == sensor_id].copy()
df = df[df[channel].notna()].copy()

sample_per_action = (
    df.groupby("action_id")["sample_id"]
      .apply(lambda x: x.drop_duplicates().sample(1, random_state=random_state).iloc[0])
      .to_dict()
)

y_min = df[channel].quantile(0.01)
y_max = df[channel].quantile(0.99)

actions = sorted(sample_per_action.keys())

# 这里把画布放大
fig, axes = plt.subplots(4, 4, figsize=(22, 16))
axes = axes.flatten()

for i, action_id in enumerate(actions):
    ax = axes[i]
    sample_id = sample_per_action[action_id]

    g = df[
        (df["action_id"] == action_id) &
        (df["sample_id"] == sample_id)
    ].sort_values("time_index").head(max_points)

    ax.scatter(g["time_index"], g[channel], s=10, alpha=0.8)
    ax.set_title(f"A{action_id}: {action_map.get(action_id, '')}", fontsize=10, pad=10)
    ax.set_xlim(0, max_points)
    ax.set_ylim(y_min, y_max)

    # 只给最下面一行加 x 轴标题，避免重叠
    if i >= 12:
        ax.set_xlabel("Time Index")

    # 只给最左边一列加 y 轴标题
    if i % 4 == 0:
        ax.set_ylabel(channel)

for j in range(len(actions), len(axes)):
    axes[j].axis("off")

fig.suptitle(
    f"Raw Scatter by Action (first {max_points} points) | Sensor {sensor_id} | {channel}",
    fontsize=14,
    y=0.98
)

# 手动拉大子图间距
fig.subplots_adjust(
    left=0.06,
    right=0.98,
    bottom=0.06,
    top=0.92,
    wspace=0.32,   # 横向间距
    hspace=0.42    # 纵向间距
)

plt.show()
