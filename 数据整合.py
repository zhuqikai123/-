from pathlib import Path
import re
import numpy as np
import pandas as pd
from scipy.io import loadmat

# ========= 1. 路径设置 =========
DATA_DIR = Path("/Users/mac/Desktop/WARD1.0")   # 改成你的实际路径

OUTPUT_DIR = Path("/Users/mac/Desktop/WARD_output")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_METADATA = OUTPUT_DIR / "metadata.csv"
OUT_SIGNALS = OUTPUT_DIR / "signals_long.csv"


# ========= 2. 文件名解析 =========
# 例如 a10t5.mat -> action_id=10, trial_id=5
FILENAME_PATTERN = re.compile(r"a(\d+)t(\d+)\.mat$", re.IGNORECASE)


def parse_filename(file_path: Path):
    m = FILENAME_PATTERN.match(file_path.name)
    if not m:
        return None, None
    action_id = int(m.group(1))
    trial_id = int(m.group(2))
    return action_id, trial_id


def parse_subject_id(subject_folder_name: str):
    # 例如 Subject12 -> 12
    m = re.search(r"(\d+)", subject_folder_name)
    if m:
        return int(m.group(1))
    return None


# ========= 3. 从 mat 中取出结构字段 =========
def matlab_struct_to_dict(mat_obj):
    """
    尝试把 scipy 读出的 mat struct 转成更容易访问的形式。
    """
    result = {}
    if hasattr(mat_obj, "_fieldnames"):
        for field in mat_obj._fieldnames:
            result[field] = getattr(mat_obj, field)
    return result


def safe_scalar(x):
    """
    把 MATLAB 读出来的标量/数组尽量转成 Python 标量。
    """
    if x is None:
        return None
    if isinstance(x, str):
        return x
    if isinstance(x, bytes):
        return x.decode(errors="ignore")
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return None
        if x.size == 1:
            return x.item()
        return x
    return x


def extract_wearable_data(mat_path: Path):
    """
    读取单个 .mat 文件，并提取 WearableData。
    返回:
      meta_dict, sensor_arrays
    其中:
      meta_dict: trial 元信息
      sensor_arrays: list，每个元素是一个二维数组，形状大概率为 (T, 5) 或 (5, T)
    """
    data = loadmat(mat_path, struct_as_record=False, squeeze_me=True)

    if "WearableData" not in data:
        raise ValueError(f"{mat_path} 中没有找到变量 'WearableData'")

    wd = data["WearableData"]
    wd_dict = matlab_struct_to_dict(wd)

    version = safe_scalar(wd_dict.get("Version"))
    date = safe_scalar(wd_dict.get("Date"))
    class_id = safe_scalar(wd_dict.get("Class"))
    subject = safe_scalar(wd_dict.get("Subject"))
    age = safe_scalar(wd_dict.get("Age"))
    reading = wd_dict.get("Reading")

    # Reading 应该是多个传感器组成的 cell
    # squeeze_me=True 后，通常会变成 ndarray(object) 或 list-like
    sensor_arrays = []

    if isinstance(reading, np.ndarray):
        if reading.dtype == object:
            for item in reading.flat:
                arr = np.array(item)
                sensor_arrays.append(arr)
        else:
            # 万一不是 object，但本身就是单个数组
            sensor_arrays.append(np.array(reading))
    elif isinstance(reading, (list, tuple)):
        for item in reading:
            sensor_arrays.append(np.array(item))
    else:
        # 兜底：只有一个传感器对象
        sensor_arrays.append(np.array(reading))

    meta = {
        "version": version,
        "date": date,
        "class_from_mat": class_id,
        "subject_from_mat": subject,
        "age": age,
    }
    return meta, sensor_arrays


# ========= 4. 统一传感器矩阵方向 =========
def normalize_sensor_array(arr: np.ndarray):
    """
    目标输出形状: (T, 5)
    原始文档里写的是 5 x t，但 scipy 读取后有时会表现成 (5, T)，有时可能已经是 (T, 5)
    """
    arr = np.asarray(arr)

    if arr.ndim != 2:
        raise ValueError(f"传感器数组维度不是2维，而是 {arr.ndim} 维，shape={arr.shape}")

    # 情况1: (5, T) -> 转置成 (T, 5)
    if arr.shape[0] == 5 and arr.shape[1] != 5:
        return arr.T

    # 情况2: (T, 5) -> 直接返回
    if arr.shape[1] == 5:
        return arr

    # 情况3: 恰好 (5,5)，无法靠形状判断，只能默认按 (T,5)
    if arr.shape == (5, 5):
        return arr

    raise ValueError(f"无法识别传感器数组方向，shape={arr.shape}")


# ========= 5. 主流程 =========
metadata_rows = []
signal_rows = []

sample_counter = 0

subject_dirs = sorted([p for p in DATA_DIR.iterdir() if p.is_dir()])

for subject_dir in subject_dirs:
    subject_id_from_folder = parse_subject_id(subject_dir.name)

    mat_files = sorted(subject_dir.glob("*.mat"))

    for mat_file in mat_files:
        action_id_from_name, trial_id = parse_filename(mat_file)
        if action_id_from_name is None:
            print(f"跳过无法解析文件名: {mat_file.name}")
            continue

        sample_counter += 1
        sample_id = f"S{subject_id_from_folder:02d}_A{action_id_from_name:02d}_T{trial_id:02d}"

        try:
            meta, sensor_arrays = extract_wearable_data(mat_file)
        except Exception as e:
            print(f"读取失败: {mat_file} -> {e}")
            continue

        normalized_sensors = []
        sensor_lengths = []

        for i, arr in enumerate(sensor_arrays, start=1):
            try:
                arr2 = normalize_sensor_array(arr)
                normalized_sensors.append(arr2)
                sensor_lengths.append(arr2.shape[0])
            except Exception as e:
                print(f"传感器 {i} 处理失败: {mat_file} -> {e}")

        if len(normalized_sensors) == 0:
            print(f"没有可用传感器数据: {mat_file}")
            continue

        # 有时不同传感器长度可能略有差异，取最短长度对齐
        n_timepoints = min(sensor_lengths)
        n_sensors = len(normalized_sensors)

        metadata_rows.append({
            "sample_id": sample_id,
            "file_name": mat_file.name,
            "file_path": str(mat_file),
            "subject_id": subject_id_from_folder,
            "subject_id_from_mat": meta["subject_from_mat"],
            "age": meta["age"],
            "action_id": action_id_from_name,
            "action_id_from_mat": meta["class_from_mat"],
            "trial_id": trial_id,
            "date": meta["date"],
            "version": meta["version"],
            "n_sensors": n_sensors,
            "n_timepoints": n_timepoints,
        })

        # 生成长表
        for sensor_id, sensor_mat in enumerate(normalized_sensors, start=1):
            sensor_mat = sensor_mat[:n_timepoints, :]

            for time_index in range(n_timepoints):
                row = sensor_mat[time_index, :]

                # 缺失值 Inf 改成 NaN，更适合后续分析
                row = np.where(np.isinf(row), np.nan, row)

                signal_rows.append({
                    "sample_id": sample_id,
                    "subject_id": subject_id_from_folder,
                    "action_id": action_id_from_name,
                    "trial_id": trial_id,
                    "sensor_id": sensor_id,
                    "time_index": time_index,
                    "acc_x": row[0],
                    "acc_y": row[1],
                    "acc_z": row[2],
                    "gyro_x": row[3],
                    "gyro_y": row[4],
                })

# ========= 6. 导出 =========
metadata_df = pd.DataFrame(metadata_rows)
signals_df = pd.DataFrame(signal_rows)

metadata_df.to_csv(OUT_METADATA, index=False, encoding="utf-8-sig")
signals_df.to_csv(OUT_SIGNALS, index=False, encoding="utf-8-sig")

print(f"完成。")
print(f"metadata.csv 行数: {len(metadata_df)}")
print(f"signals_long.csv 行数: {len(signals_df)}")
print(f"输出文件:")
print(f"  - {OUT_METADATA.resolve()}")
print(f"  - {OUT_SIGNALS.resolve()}")
