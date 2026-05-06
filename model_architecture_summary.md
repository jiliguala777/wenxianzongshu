# 模型架构与参数全面记录

> 最后更新时间: 2026-04-27
> 项目路径: `e:\VScode Projects\codes\wenxianzongshu`

---

## 目录
1. [项目概览与目录结构](#项目概览与目录结构)
2. [各时间尺度文件夹配置对比](#各时间尺度文件夹配置对比)
3. [数据处理流程 (model_utils.py)](#数据处理流程)
4. [深度学习模型 (01-03)](#深度学习模型)
5. [树模型 (04-07)](#树模型)
6. [远程运行脚本 (run_models.py)](#远程运行脚本)
7. [各尺度 model_utils.py 差异矩阵](#各尺度-model_utilspy-差异矩阵)
8. [已知问题与关注点](#已知问题与关注点)

---

## 项目概览与目录结构

本项目是一个**多时间尺度建筑供热负荷预测系统**，共包含 **7 个预测模型**（3 个深度学习 + 4 个树模型），分别在 5 个时间分辨率（1分钟、5分钟、10分钟、30分钟、60分钟）上独立运行。每个时间尺度拥有**完全独立**的代码副本，以便针对不同尺度单独调优而不互相影响。

### 目录结构

```
wenxianzongshu/
├── 1/                          # 1分钟尺度
│   ├── model/                  # 模型脚本
│   │   ├── model_utils.py
│   │   ├── run_models.py
│   │   ├── 01_CNN+LSTM.py / _remote.py
│   │   ├── 02_CNN+GRU.py / _remote.py
│   │   ├── 03_LSTM+GRU.py / _remote.py
│   │   ├── 04_CatBoost.py / _remote.py
│   │   ├── 05_LightGBM.py / _remote.py
│   │   ├── 06_GBDT.py / _remote.py
│   │   └── 07_XGBoost.py / _remote.py
│   ├── log/                    # 运行日志
│   └── result/                 # 运行结果
├── 5/                          # 5分钟尺度 (结构同上)
│   ├── model/ ...
│   ├── log/
│   └── result/
├── 10/                         # 10分钟尺度 (结构同上)
│   ├── model/ ...
│   ├── log/
│   └── result/
├── 30/                         # 30分钟尺度 (结构同上)
│   ├── model/ ...
│   ├── log/
│   └── result/
├── 60/                         # 60分钟尺度 (结构同上)
│   ├── model/ ...
│   ├── log/
│   └── result/
└── train_data/                 # 所有时间尺度共用的数据目录
    ├── data_1_with_time_features.xlsx
    ├── data_5_perfect_T.xlsx
    ├── data_10_with_time_features.xlsx
    ├── data_30_with_time_features.xlsx
    └── data_60_with_time_features.xlsx
```

> [!NOTE]
> 所有 5 个时间尺度文件夹结构完全统一：`model/` 存放模型脚本，`log/` 存放运行日志，`result/` 存放运行结果。`run_models.py` 中通过 `SCALE_FOLDER = os.path.dirname(CURRENT_DIR)` 向上跳一层到尺度目录，再通过 `ROOT_DIR = os.path.dirname(SCALE_FOLDER)` 定位到项目根目录 `wenxianzongshu/`，从而正确找到 `train_data/` 下的数据文件。

### 模型清单

| 编号 | 模型名称 | 类型 | 框架 |
|------|---------|------|------|
| 01 | CNN+LSTM | 深度学习 | TensorFlow/Keras |
| 02 | CNN+GRU | 深度学习 | TensorFlow/Keras |
| 03 | LSTM+GRU | 深度学习 | TensorFlow/Keras |
| 04 | CatBoost | 树模型 | CatBoost |
| 05 | LightGBM | 树模型 | LightGBM |
| 06 | GBDT | 树模型 | sklearn GradientBoostingRegressor |
| 07 | XGBoost | 树模型 | XGBoost |

每个模型都有 **本地版** (`.py`) 和 **远程版** (`_remote.py`)，远程版通过 `run_models.py` 统一调度上传到远程服务器执行。

---

## 各时间尺度文件夹配置对比

### run_models.py 配置对比

| 配置项 | 1分钟 | 5分钟 | 10分钟 | 30分钟 | 60分钟 |
|--------|-------|-------|--------|--------|--------|
| **数据文件** | data_1_with_time_features.xlsx | data_5_perfect_T.xlsx | data_10_with_time_features.xlsx | data_30_with_time_features.xlsx | data_60_with_time_features.xlsx |
| **window_size** | 720 | 144 | 72 | 24 | 12 |
| **batch_size** | 16 | 16 | 16 | 16 | 16 |
| **epochs** | 40 | 40 | 40 | 40 | 40 |
| **kernel_size** | 3 | 3 | 3 | 3 | 3 |
| **lr** (默认) | 5e-4 | 5e-4 | 5e-4 | 5e-4 | 5e-4 |
| **lr_patience** (默认) | 2 | 2 | 2 | 2 | 2 |
| **远程路径** | scale_1 | scale_5 | scale_10 | scale_30 | scale_60 |
| **日志文件** | run_1.log | run_5.log | run_10.log | run_30.log | run_60.log |
| **输出目录** | result | result | result | result | result |

> [!NOTE]
> **window_size 设计逻辑**: 各尺度的 window_size 均覆盖约 **12小时** 的历史数据：
> - 1min: 720步 × 1min = 720min = 12h
> - 5min: 144步 × 5min = 720min = 12h
> - 10min: 72步 × 10min = 720min = 12h
> - 30min: 24步 × 30min = 720min = 12h
> - 60min: 12步 × 60min = 720min = 12h

### model_utils.py 配置对比

| 配置项 | 1分钟 | 5分钟 | 10分钟 | 30分钟 | 60分钟 |
|--------|-------|-------|--------|--------|--------|
| **DEFAULT_DATA_FILE** | data_1_with_time_features.xlsx | data_5_perfect_T.xlsx | data_10_with_time_features.xlsx | data_30_with_time_features.xlsx | data_60_with_time_features.xlsx |
| **DEFAULT_MAX_ROWS** | None | None | None | None | None |
| **SENSOR_FEATURE_COLS** | Tout, Tin, RH, Ts, Tr | Tout, Tin, RH, Ts, Tr | Tout, Tin, RH, Ts, Tr | Tout, Tin, RH, Ts, Tr | Tout, Tin, RH, Ts, Tr |
| **get_feature_cols()** | +Ts, Tr ✅ | +Ts, Tr ✅ | +Ts, Tr ✅ | +Ts, Tr ✅ | +Ts, Tr ✅ |
| **3-sigma 异常值过滤** | ✅ 已统一 | ✅ 已统一 | ✅ 已统一 | ✅ 已统一 | ✅ 已统一 |
| **interpolate_nans** | True (默认) | True (默认) | True (默认) | True (默认) | True (默认) |

---

## 数据处理流程

### 共用模块: model_utils.py

每个时间尺度文件夹中都有独立的 `model_utils.py`，结构统一，仅 `DEFAULT_DATA_FILE` 不同。

#### 特征列定义
```python
SENSOR_FEATURE_COLS = ["Tout", "Tin", "RH", "Ts", "Tr"]    # 5 个传感器特征
TIME_FEATURE_COLS = [
    "hour_sin", "hour_cos",       # 小时编码
    "minute_sin", "minute_cos",   # 分钟编码
    "dow_sin", "dow_cos",         # 星期几编码
    "month_sin", "month_cos",     # 月份编码
    "is_weekend",                 # 是否周末 (0/1)
]
FEATURE_COLS = SENSOR_FEATURE_COLS + TIME_FEATURE_COLS  # 共 14 个特征
TARGET_COL = "Load"
```

> [!IMPORTANT]
> **2026-04-27 重大更新**: 所有 5 个尺度的 `get_feature_cols()` 现已统一返回 `["Tout", "Tin", "RH", "Ts", "Tr"] + TIME_FEATURE_COLS`（共 14 个特征）。之前 10/30/60 尺度曾错误地排除了供回水温度 Ts 和 Tr，仅使用 12 个特征。

#### load_base_dataframe() 函数 — 数据加载与清洗

```python
def load_base_dataframe(data_path=None, max_rows=None, interpolate_nans=True):
```

**完整处理流程:**

```mermaid
flowchart TD
    A["读取 Excel 文件"] --> B["提取前5列: Date, Tout, Tin, RH, Load"]
    B --> C{"Excel 中是否\n存在 Ts, Tr 列?"}
    C -->|是| D["追加 Ts, Tr 列"]
    C -->|否| E["仅使用基础5列"]
    D --> F{"interpolate_nans\n= True?"}
    E --> F
    F -->|是| G["**3-sigma 异常值过滤**\n对 Tout,Tin,RH,Ts,Tr,Load\n超出 μ±3σ 的值标记为 NaN"]
    G --> H["线性插值填充 NaN\n(双向, limit_direction='both')"]
    F -->|否| I["跳过清洗"]
    H --> J["dropna() 删除剩余 NaN"]
    I --> J
    J --> K["解析 Date 为 datetime"]
    K --> L["生成时间特征\n(sin/cos 编码)"]
    L --> M{"max_rows\n设置?"}
    M -->|是| N["截取前 N 行"]
    M -->|否| O["保留全部"]
```

> [!IMPORTANT]
> **3-sigma 异常值过滤逻辑** (2026-04-27 新增，已统一植入所有尺度):
> ```python
> for col in ["Tout", "Tin", "RH", "Ts", "Tr", "Load"]:
>     col_mean = df[col].mean()
>     col_std = df[col].std()
>     l_bound = col_mean - 3 * col_std
>     u_bound = col_mean + 3 * col_std
>     df.loc[(df[col] < l_bound) | (df[col] > u_bound), col] = np.nan
> ```
> 异常值被标记为 NaN 后，由后续的线性插值步骤自动填充。

#### 数据集划分策略

- **时间序列划分**（按时间顺序，不打乱）: `train_ratio=0.8`（前80%训练，后20%测试）
- **深度学习模型** 额外从训练集尾部中划出 `validation_split=0.1` 用于验证和 EarlyStopping
- **树模型** 不需要验证集，直接 80/20 划分

#### build_lag_feature_dataset() — 树模型特征构建

```python
def build_lag_feature_dataset(df, feature_cols, target_col, lag_steps=60):
```

为树模型构建**滞后特征矩阵**:
- 对每个传感器特征 (Tout, Tin, RH, Ts, Tr) 生成 lag_1 ~ lag_N 列
- 对目标变量 Load 也生成 lag_1 ~ lag_N 列
- 时间特征 (sin/cos) **不** 做滞后，直接保留当前时刻值
- 最终特征总数 = `14（当前特征）+ 5×N（传感器滞后）+ N（负荷滞后）= 14 + 6N`

---

## 深度学习模型

### 共同特性

所有深度学习模型 (01/02/03) 共享以下特性:

| 特性 | 说明 |
|------|------|
| 序列构建 | `sliding_window_view` 滑动窗口 |
| 训练方式 | `shuffle=False`（保持时间顺序） |
| EarlyStopping | `patience=10~15`, `restore_best_weights=True` |
| ReduceLROnPlateau | `factor=0.5`, `min_lr=1e-5` |
| TerminateOnNaN | 自动终止含 NaN 的训练 |
| 随机种子 | `SEED=42`（numpy + tensorflow 双固定） |

### 深度学习模型中的额外 3-sigma 处理

> [!WARNING]
> 除了 `model_utils.py` 中统一的 3-sigma 过滤外，所有深度学习模型的 `prepare_dataset()` 函数内部还保留了一层**额外的条件式 3-sigma**:
> ```python
> is_high_freq = "data_1_" in str(resolved_path) or "data_5_" in str(resolved_path)
> if is_high_freq:
>     # 对特征和目标再做一次 3-sigma + interpolate + bfill/ffill
> ```
> 这意味着 1分钟和5分钟数据会经历**双重 3-sigma 过滤**，而 10/30/60 仅经历底层的一次。这是有意为之——高频数据噪声更大，需要更严格的清洗。

---

### 01. CNN+LSTM

````carousel
#### 远程版 (`01_CNN+LSTM_remote.py`) — 实际部署版本

**模型结构:**
```
Input(ntimesteps, nfeatures=14)
  → Conv1D(32, kernel=5, relu, padding="same")
  → MaxPooling1D(pool=2, padding="same")
  → Bidirectional(LSTM(64))          # 双向 LSTM, 单层
  → Dropout(0.2)
  → Dense(1)
```

**关键参数:**
| 参数 | 值 |
|------|-----|
| conv_filters | 32 |
| kernel_size | 5 (可通过命令行覆盖) |
| pool_size | 2 |
| lstm_units_1 | 64 (Bidirectional → 实际输出128维) |
| dropout | 0.2 |
| learning_rate | 5e-4 |
| clipnorm | 1.0 |
| loss | **Huber** |
| batch_size | 128 (默认; run_models 覆盖为16) |
| epochs | 40 |
| window_size | 60 (默认; 由 run_models 覆盖) |

**数据预处理 (X → y):**
- X: `MinMaxScaler(0, 1)` + `clip(0, 1)`
- y: **log1p → StandardScaler** (先取 log1p，再标准化)
- 逆变换: **expm1** + `clip(≥0)`
<!-- slide -->
#### 本地版 (`01_CNN+LSTM.py`)

**模型结构 (⚠️ 不同于远程版):**
```
Input(ntimesteps, nfeatures=14)
  → Conv1D(32, kernel=5, relu)                # 无 padding
  → MaxPooling1D(pool=2)                      # 无 padding
  → LSTM(64, return_sequences=True)
  → LSTM(32)
  → Dropout(0.2)
  → Dense(1)
```

> [!WARNING]
> 本地版与远程版架构差异较大:
> | 差异点 | 本地版 | 远程版 |
> |--------|--------|--------|
> | Conv1D padding | 无 | **same** |
> | MaxPooling1D padding | 无 | **same** |
> | LSTM 结构 | 2层 (64→32) | **Bidirectional(64) 单层** |
> | clipnorm | 0.01 | 1.0 |
````

---

### 02. CNN+GRU

````carousel
#### 远程版 (`02_CNN+GRU_remote.py`) — 实际部署版本

**模型结构:**
```
Input(ntimesteps, nfeatures=14)
  → Conv1D(32, kernel=8, relu)          # 三层卷积, kernel 自适应
  → Conv1D(64, kernel=8, relu)
  → Conv1D(64, kernel=8, relu)
  → MaxPooling1D(pool=2)
  → GRU(64)
  → Dropout(0.0641)
  → Dense(1, activation="sigmoid")     # ← sigmoid 输出
```

**关键参数:**
| 参数 | 值 |
|------|-----|
| conv_filters | 32 / 64 / 64 (三层) |
| kernel_size | 8 (自适应: ≤24步时用3) |
| pool_size | 2 |
| gru_units | 64 |
| dropout | 0.0641 |
| learning_rate | 1e-3 |
| clipnorm | 1.0 |
| loss | **MSE** |
| batch_size | 128 (默认; run_models 覆盖为16) |
| epochs | 40 |

**数据预处理:**
- X: **StandardScaler** (标准化，非归一化)
- y: **MinMaxScaler(0, 1)** → 配合 sigmoid 输出
- `interpolate_nans=True`

**kernel_size 自适应逻辑:**
```python
effective_kernel_size = kernel_size if kernel_size is not None else (3 if ntimesteps <= 24 else 8)
```
<!-- slide -->
#### 本地版 (`02_CNN+GRU.py`)

结构与参数 **完全相同**。

**唯一差异**: 本地版 `load_base_dataframe(interpolate_nans=True)` 也已开启插值 (与远程版一致)。
````

---

### 03. LSTM+GRU

````carousel
#### 远程版 (`03_LSTM+GRU_remote.py`) — 实际部署版本

**模型结构:**
```
Input(ntimesteps, nfeatures=14)
  → Bidirectional(LSTM(64, return_sequences=True))
  → Dropout(0.2)
  → GRU(64)
  → Dropout(0.2)
  → Dense(1)
```

**关键参数:**
| 参数 | 值 |
|------|-----|
| lstm_units_1 | 64 (Bidirectional → 实际输出128维) |
| gru_units | 64 |
| dropout | 0.2 |
| learning_rate | 3e-4 (build_model 默认; train_and_evaluate 传递相同值) |
| clipnorm | 1.0 |
| loss | **MSE** |
| batch_size | 128 (默认; run_models 覆盖为16) |
| epochs | 40 |
| early_stopping_patience | **15** (比01/02的10更大) |

**数据预处理:**
- X: **MinMaxScaler(0, 1)**
- y: **MinMaxScaler(0, 1)**
- `interpolate_nans=True`
- **额外**: 输入特征做 `rolling(window=5).mean()` 滑动平均降噪

> [!NOTE]
> 03_remote 版本在 `train_and_evaluate()` 中实际传递的参数是:
> `lstm_units_1=64, gru_units=64, dropout=0.2, lr=3e-4`，
> 与 `build_model()` 的默认值一致，不存在之前记录的参数不一致问题。
<!-- slide -->
#### 本地版 (`03_LSTM+GRU.py`)

**模型结构 (⚠️ 与远程版差异巨大):**
```
Input(ntimesteps, nfeatures=14)
  → LSTM(16, return_sequences=True)
  → LSTM(16, return_sequences=True)
  → GRU(16)
  → Dropout(0.0641)
  → Dense(1)
```

**关键参数差异:**
| 参数 | 本地版 | 远程版 |
|------|--------|--------|
| LSTM 结构 | 2层 LSTM(16→16) | **Bidirectional(LSTM(64)) 单层** |
| GRU units | 16 | **64** |
| dropout | 0.0641 | **0.2** (两处) |
| learning_rate | **1e-4** | **3e-4** |
| loss | mse | mse |
| batch_size | **32** | **128** |
| epochs | **20** | **40** |
| early_stopping_patience | 10 | **15** |
| 滑动平均 | 无 | **smooth_window=5** |
````

---

## 树模型

所有树模型在 5 个时间尺度中的代码和参数**完全一致**，仅通过命令行参数 `--data` 和 `--window_size` 区分不同尺度的数据。

### 04. CatBoost

| 参数 | 本地版 | 远程版 |
|------|--------|--------|
| iterations | 700 | 700 |
| depth | 8 | 8 |
| learning_rate | 0.03 | 0.03 |
| l2_leaf_reg | 5.0 | 5.0 |
| loss_function | RMSE | RMSE |
| lag_steps | 60 (默认; `--window_size` 覆盖) | 同左 |
| 保存模型 | 否 | **是** (.cbm) |

### 05. LightGBM

| 参数 | 值 |
|------|-----|
| n_estimators | 500 |
| learning_rate | 0.05 |
| num_leaves | 31 |
| subsample | 0.9 |
| colsample_bytree | 0.9 |

### 06. GBDT (sklearn GradientBoostingRegressor)

| 参数 | 值 |
|------|-----|
| n_estimators | 500 |
| learning_rate | 0.05 |
| max_depth | 3 |
| subsample | 0.9 |

### 07. XGBoost

| 参数 | 值 |
|------|-----|
| n_estimators | 600 |
| learning_rate | 0.05 |
| max_depth | 4 |
| subsample | 0.9 |
| colsample_bytree | 0.9 |
| objective | reg:squarederror |
| 保存模型 (remote) | **是** (.json) |

---

## 远程运行脚本

### run_models.py 统一调度流程

每个时间尺度文件夹中都有独立的 `run_models.py`，通过 SSH 连接远程服务器执行所有 7 个模型。

```mermaid
flowchart TD
    A["SSH 连接远程服务器\n(43.159.58.82)"] --> B["上传模型脚本 + model_utils.py"]
    B --> C["遍历 CONFIGS 配置"]
    C --> D["上传数据文件到远程"]
    D --> E["依次运行 7 个 _remote.py 脚本"]
    E --> F["下载结果到本地 result/ 目录"]
    F --> G["打印 Metrics Summary 表格"]
    G --> H["清理远程文件"]
```

**远程服务器信息:**
| 项目 | 值 |
|------|-----|
| Host | 43.159.58.82 |
| Port | 22 |
| User | ubuntu |
| Python | /home/ubuntu/miniforge3/envs/wenxianzongshu/bin/python |

**深度学习模型命令行格式:**
```bash
python {script} --data {file} --output_dir {out} \
    --window_size {window} --batch_size {batch} --epochs {epochs} \
    --learning_rate {lr} --lr_patience {lr_p} --kernel_size {kernel}
```

**树模型命令行格式** (不传入 lr/kernel 等深度学习专用参数):
```bash
python {script} --data {file} --output_dir {out} \
    --window_size {window} --batch_size {batch} --epochs {epochs}
```

> [!NOTE]
> 树模型虽然接收了 `--batch_size` 和 `--epochs` 参数（因为 argparse 定义了），但这些参数**在代码内部并未使用**。

### 日志与输出

| 时间尺度 | 日志路径 | 结果路径 |
|---------|---------|---------|
| 1min | `1/log/run_1.log` | `1/result/` |
| 5min | `5/log/run_5.log` | `5/result/` |
| 10min | `10/log/run_10.log` | `10/result/` |
| 30min | `30/log/run_30.log` | `30/result/` |
| 60min | `60/log/run_60.log` | `60/result/` |

---

## 各尺度 model_utils.py 差异矩阵

> [!TIP]
> 以下矩阵确认所有 5 个尺度的 model_utils.py 现已**高度统一**，仅 `DEFAULT_DATA_FILE` 不同。

| 配置/功能 | 1/ | 5/ | 10/model/ | 30/model/ | 60/model/ |
|-----------|----|----|-----------|-----------|-----------|
| SENSOR_FEATURE_COLS | Tout,Tin,RH,Ts,Tr | ✅ 同左 | ✅ 同左 | ✅ 同左 | ✅ 同左 |
| TIME_FEATURE_COLS (9个) | ✅ | ✅ | ✅ | ✅ | ✅ |
| get_feature_cols() | +Ts+Tr (14列) | ✅ 同左 | ✅ 同左 | ✅ 同左 | ✅ 同左 |
| DEFAULT_MAX_ROWS | None | None | None | None | None |
| 3-sigma 过滤 | ✅ | ✅ | ✅ | ✅ | ✅ |
| interpolate_nans 默认值 | True | True | True | True | True |
| build_lag_feature_dataset | ✅ 传感器+Load滞后 | ✅ 同左 | ✅ 同左 | ✅ 同左 | ✅ 同左 |
| calc_metrics | MAE,RMSE,MAPE,CVRMSE,R² | ✅ 同左 | ✅ 同左 | ✅ 同左 | ✅ 同左 |

---

## 数据预处理差异对比 (所有模型)

| 模型 | X Scaler | y Scaler | 特殊处理 | 输出层 |
|------|----------|----------|---------|--------|
| 01 CNN+LSTM | MinMaxScaler + clip(0,1) | **log1p + StandardScaler** | expm1 + clip(≥0) 逆变换 | Dense(1) |
| 02 CNN+GRU | **StandardScaler** | MinMaxScaler(0,1) | sigmoid 输出限制在[0,1] | Dense(1, **sigmoid**) |
| 03 LSTM+GRU | MinMaxScaler(0,1) | MinMaxScaler(0,1) | rolling(5).mean() 平滑 | Dense(1) |
| 04-07 树模型 | 无缩放 (原始 + 滞后特征) | 无缩放 | N步滞后特征展开 | — |

> [!WARNING]
> 每个深度学习模型的缩放策略都不同！3种模型使用了3种不同的 X-y scaler 组合。

---

## 已知问题与关注点

### 1. 深度学习模型中的双重 3-sigma 问题

高频数据 (1min/5min) 会经历**两次** 3-sigma 过滤:
1. `model_utils.py` 的 `load_base_dataframe()` 中 (所有尺度统一)
2. 各 DL 模型脚本的 `prepare_dataset()` 中 (`is_high_freq` 条件判断)

而中低频数据 (10/30/60) 仅经历第一次。这是合理的设计——高频数据噪声更大——但需要明确意识到这一不对称性。

### 2. 本地版与远程版架构差异

| 模型 | 结构差异 | 严重程度 |
|------|---------|---------|
| 01 CNN+LSTM | ⚠️ **大** (双向LSTM vs 双层LSTM, padding差异) | 高 |
| 02 CNN+GRU | ✅ 相同 | — |
| 03 LSTM+GRU | ⚠️ **大** (BiLSTM(64) vs 2×LSTM(16), 容量差8倍) | 高 |
| 04-07 树模型 | ✅ 相同 | — |

> [!CAUTION]
> **01 和 03 的本地版与远程版产生的结果完全不可比！** 远程版是经过调优的增强版本，本地版保持了原始小模型。实际实验请**始终使用远程版** (通过 run_models.py 执行)。

### 3. 02_CNN+GRU 的 sigmoid 限制

模型输出使用了 `Dense(1, activation="sigmoid")`，预测值被硬性限制在 [0,1] 范围（缩放后）。
如果数据分布在缩放后接近边界（如极端值被压至接近0或1），sigmoid 的梯度饱和可能限制模型学习能力。

### 4. 60分钟 run_models.py 的 ROOT_DIR 计算特殊性

`60/model/run_models.py` 中:
```python
SCALE_FOLDER = os.path.dirname(CURRENT_DIR)   # 即 60/ 目录
ROOT_DIR = os.path.dirname(SCALE_FOLDER)       # 即 wenxianzongshu/ 根目录
```
而 `1/run_models.py` 和 `5/run_models.py` 中:
```python
SCALE_FOLDER = CURRENT_DIR                     # 即 1/ 或 5/ 目录
ROOT_DIR = os.path.dirname(SCALE_FOLDER)       # 即 wenxianzongshu/ 根目录
```
两者最终的 `ROOT_DIR` 相同，但路径深度不同。**30/ 和 10/ 的 run_models.py** 也使用了 `SCALE_FOLDER = CURRENT_DIR` 而非 `os.path.dirname(CURRENT_DIR)`，这可能导致它们的 `ROOT_DIR` 指向 `30/model/` 或 `10/model/` 的父目录（即 `30/` 或 `10/`），而非项目根目录。

> [!WARNING]
> **10/ 和 30/ 的 ROOT_DIR 可能不正确**: 由于 `SCALE_FOLDER = CURRENT_DIR` (指向 `10/model/` 或 `30/model/`)，`ROOT_DIR = os.path.dirname(SCALE_FOLDER)` 指向 `10/` 或 `30/`，而数据文件在 `wenxianzongshu/train_data/` 下。这意味着 `local_data = os.path.join(ROOT_DIR, "train_data", data_file)` 会去 `10/train_data/` 或 `30/train_data/` 找文件。**请确认这些目录下确实有对应的数据文件，或者修正 ROOT_DIR 的计算。**

---

## 评估指标说明

所有模型输出 5 个评估指标:

| 指标 | 公式 | 说明 |
|------|------|------|
| MAE | `mean(|y_true - y_pred|)` | 平均绝对误差 |
| RMSE | `sqrt(mean((y_true - y_pred)²))` | 均方根误差 |
| MAPE | `mean(|y_true - y_pred| / y_true) × 100` | 平均绝对百分比误差 (%) |
| CVRMSE | `RMSE / mean(|y_true|) × 100` | 变异系数均方根误差 (%) |
| R² | `1 - SS_res / SS_tot` | 决定系数 (越接近1越好) |

> [!NOTE]
> MAPE 计算时跳过 |y_true| < 1e-6 的样本以避免除零错误。

---

## 历史输出结果目录

| 目录 | 说明 |
|------|------|
| `1/result/` | 1分钟全模型最新结果 |
| `5/result/` | 5分钟全模型最新结果 |
| `10/result/` | 10分钟全模型最新结果 |
| `30/result/` | 30分钟全模型最新结果 |
| `60/result/` | 60分钟全模型最新结果 |
| `result{X}` | 各尺度早期全模型结果 (旧格式) |
| `result{X}_02` | 第二轮实验结果 |
| `output_excel*` | 各种历史输出 (旧格式) |
