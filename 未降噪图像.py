from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# ========= 1. 路径 =========
DATA_DIR = Path("/Users/mac/Desktop/WARD_output")
INPUT_FILE = DATA_DIR / "signals_reference_leftankle_vertical.csv"
OUTPUT_FILE = DATA_DIR / "raw_reference_signals_no_red.png"

# ========= 2. 读取数据 =========
df_ref = pd.read_csv(INPUT_FILE)

# ========= 3. 只保留你前面展示的动作 =========
keep_actions = [4, 5, 6, 8, 9, 13]
df_ref = df_ref[df_ref["action_id"].isin(keep_actions)].copy()

action_map = {
    4: "Walk Forward",
    5: "Walk Left Circle",
    6: "Walk Right Circle",
    8: "Turn Right",
    9: "Go Upstairs",
    13: "Push Wheelchair"
}

# ========= 4. 如果你想固定成你截图里的样本，就直接写死 =========
sample_id_map = {
    4: "S01_A04_T01",
    5: "S01_A05_T01",
    6: "S01_A06_T01",
    8: "S01_A08_T01",
    9: "S01_A09_T01",
    13: "S01_A13_T01",
}

# ========= 5. 作图 =========
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

plot_actions = [4, 5, 6, 8, 9, 13]

for i, action_id in enumerate(plot_actions):
    ax = axes[i]

    sub = df_ref[df_ref["action_id"] == action_id].copy()
    if sub.empty:
        ax.axis("off")
        continue

    sample_id = sample_id_map[action_id]

    g = (
        sub[sub["sample_id"] == sample_id]
        .sort_values("time_index")
        .reset_index(drop=True)
    )

    if g.empty:
        # 如果指定样本不存在，就退回该动作的第一个样本
        sample_id = sub["sample_id"].drop_duplicates().iloc[0]
        g = (
            sub[sub["sample_id"] == sample_id]
            .sort_values("time_index")
            .reset_index(drop=True)
        )

    ax.plot(g["time_index"], g["value"], linewidth=2)

    ax.set_title(
        f"A{action_id}: {action_map.get(action_id, '')}\n{sample_id}",
        fontsize=18
    )
    ax.set_xlabel("Time Index", fontsize=12)
    ax.set_ylabel("acc_z", fontsize=12)
    ax.grid(False)

plt.tight_layout()
plt.savefig(OUTPUT_FILE, dpi=300, bbox_inches="tight")
plt.show()

print("已保存:", OUTPUT_FILE)
