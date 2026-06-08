# 多方法对比实验 — 需求与待提供清单

本文档用于 **`Fivefolds2class.py` 改造 / 新脚本** 启动前，汇总已确认的设计与 **仍需你提供或确认** 的配置项。实现目标：在固定 2 s 时间窗下，逐被试对比 **CSP+KNN、FBCSP+KNN、SSCSP+KNN、EEGNet**，并统计各方法运行时间。

---

## 1. 实验目标（已确认）

| 项目 | 说明 |
|------|------|
| 任务 | 二分类运动想象（如 LLRA vs RLLA） |
| 训练模式 | **Subject-specific**（每个被试单独训练与评估） |
| 时间窗 | **固定 2 s**，相对事件 onset：**0.5 s ~ 2.5 s**（不再做滑窗 lag 扫描） |
| 对比方法 | CSP+KNN、FBCSP+KNN、SSCSP+KNN、EEGNet |
| 评估 | 80% 训练 / 20% 独立测试（分层）+ 训练集上 **5 折 StratifiedKFold** |
| 预处理原则 | **先统一预处理，再按方法分支** |
| 额外输出 | 各方法、各折、各被试的 **运行时间（秒）** 及汇总表 |

---

## 2. 四种方法定义（实现时将按此编写）

### 2.1 CSP + KNN（基线）

- 在 **单一固定频段 4–30 Hz**（Ma et al., TNSRE 2023）上滤波 → `CSP(n_components=4)` → log-var 特征  
- 可选：`SelectKBest(mutual_info_classif, k=4)`  
- `StandardScaler`（仅在训练集 fit）→ `GridSearchCV(KNeighborsClassifier, n_neighbors=[3,4,5])`  
- **不搜索频段**

### 2.2 FBCSP + KNN（Filter Bank CSP）

- **6 个固定子带**（Ma et al.）：4–8, 8–12, 12–16, 16–20, 20–24, 24–28 Hz（**无 28–32 Hz**）  
- 每个子带分别 CSP(4) → **拼接** 共 24 维特征  
- **MIBIF**（`SelectKBest(mutual_info_classif, k=4)`）从 24 维中选取最优 4 维  
- StandardScaler → KNN（GridSearch）  
- **不同于 SSCSP**：不是只保留一个 1 Hz 最优 band

### 2.3 SSCSP + KNN（Subject-Specific CSP）

- **1 Hz 步进、1–30 Hz**，共 **29 个** 1 Hz 宽子带（1–2, 2–3, …, 29–30 Hz）（Ma et al.）  
- 对每个 1 Hz band：CSP → SelectKBest → Scaler → KNN，在 **训练折** 上评估  
- **5 折平均** 后，选分类准确率最高的 band 作为该被试的 **subject-specific band**  
- 分类器：**KNN**（论文原文还使用 SVM、RF）  
- **不实现** Ma et al. Section II.D 的 Fisher score / Q3 通道分析（已确认）

### 2.4 EEGNet

- 输入：统一 crop 后的 2 s 数据，128 Hz → `(n_channels, 256, 1)`  
- 每 trial 归一化（与现脚本一致）  
- `epochs=50` 训练（Keras training epoch）  
- 在同一 80/20 划分与 5 折协议下评估

---

## 3. 你必须提供的内容（Checklist）

请在开始改代码 / 跑实验前，逐项填写或确认。可在本文件末尾 **「配置填写区」** 直接填。

### 3.1 被试与数据路径

- [ ] **被试列表** `SUB_name`（例如 `['lzy', 'zjq', ...]`）  
- [ ] **每名被试的数据是否路径规则相同**（是 / 否；若否，请给出映射表）  
- [ ] **数据根目录** `SHUJU_ROOT`（当前示例：`D:\laboratory_zmm\MotorImagery\shuju`）  
- [ ] **会话文件夹命名规则**（每人是否都是 `{被试名}/{被试名}/{日期会话}/fifdata`）  
- [ ] **每名被试对应的 SESSION_FOLDER**（若每人不同，请列表）  
- [ ] **两类 FIF 文件名**（当前示例：`S1_1_59chs_-epo.fif` / `S1_2_59chs_-epo.fif`；若被试间不同请说明）  
- [ ] **事件/标签编码**（两类在 `events[:, -1]` 中的取值，是否需要 `LabelEncoder`）

**示例填写：**

```
SUB_name = [待填]
SHUJU_ROOT = D:\laboratory_zmm\MotorImagery\shuju
路径模板 = {SHUJU_ROOT}/{subject}/{subject}/{session}/fifdata
LLRA_file = S1_1_59chs_-epo.fif
RLLA_file = S1_2_59chs_-epo.fif
```

### 3.2 通道与电极

- [x] **不 drop 通道**，使用 **59 导全通道**（与 FIF 文件名 `59chs` 一致）  
- [x] CSP / FBCSP / SSCSP / EEGNet **共用相同 59 通道**

### 3.3 统一预处理（所有方法共用）

- [ ] **宽带带通**（统一滤波时的范围，例如 1–40 Hz 或 4–32 Hz）  
- [ ] 是否 **50 Hz 陷波**（是 / 否）  
- [ ] 是否 **平均参考**（是 / 否）  
- [ ] 是否 **基线校正**（是 / 否；若是，baseline 区间）  
- [ ] **重采样率**（建议 128 Hz，与现脚本一致）  
- [ ] **crop 区间**（已确认：**tmin=0.5, tmax=2.5**）

### 3.4 各方法频段参数

- [x] **CSP 基线固定频段**：**4–30 Hz**（Ma et al., TNSRE 2023）  
- [x] **FBCSP 子带列表**：**6 段** — 4–8, 8–12, 12–16, 16–20, 20–24, 24–28 Hz；MIBIF 从 24 维选 4  
- [x] **SSCSP 1 Hz 扫描范围**：**1–30 Hz**，29 个 band（1–2 … 29–30 Hz）  
- [x] **CSP `n_components`**：4  
- [ ] **SelectKBest 的 k**：SSCSP 默认 4（论文 FBCSP 明确为 4；SSCSP 段未写死，见第 8 节 `use_sscsp_select_k_best`）

### 3.5 分类器超参数

- [ ] **KNN** `n_neighbors` 搜索范围（当前参考：`[3, 4, 5]`）  
- [ ] 是否还需要对比 SVM / RF / LDA（当前需求：**仅 KNN**；若论文要四分类器选 band，请说明）  
- [ ] **EEGNet**：训练 `epochs`（默认 50）、`batch_size`（默认 32）、学习率（默认 0.001）

### 3.6 Fisher score / Q3（Ma et al. Section II.D）

- [x] **不做 Fisher score / Q3**（不进分类 pipeline，也不单独做通道分析图）

### 3.7 交叉验证与随机种子

- [ ] 训练/测试划分比例（默认 **80/20**）  
- [ ] 折数（默认 **5**）  
- [ ] `random_state`（默认 **42**）  
- [ ] SSCSP 的 **band 选择是否 strictly 只在 train fold 内完成**（强烈建议：是，避免泄漏）

### 3.8 结果输出

- [ ] **结果保存目录名**（例如 `results_multimethod_compare`）  
- [ ] 是否需要保存 **每折模型**（.keras / pickle）  
- [ ] 是否需要 **ROC、混淆矩阵、训练曲线**（EEGNet 要；传统方法可选）  
- [ ] 计时口径：是否包含 **band 搜索时间** 计入 SSCSP / FBCSP 总耗时（建议：包含，并在表中注明）

---

## 4. 已确认 vs 待填 — 快速对照

| 配置项 | 状态 |
|--------|------|
| 时间窗 0.5–2.5 s | ✅ 已确认 |
| 不做滑窗 lag | ✅ 已确认 |
| CSP / FBCSP / SSCSP 分类器用 KNN | ✅ 已确认 |
| 先统一预处理再分方法 | ✅ 已确认 |
| 被试列表 | ⏳ 待提供 |
| 通道 drop 方案 | ✅ 不 drop，59 导全通道 |
| CSP 固定频段 | ✅ 论文默认 4–30 Hz（见第 8 节） |
| FBCSP 子带列表 | ✅ 论文 6 段 4–28 Hz（见第 8 节） |
| SSCSP 1 Hz 扫描范围 | ✅ 论文 1–30 Hz、29 band（见第 8 节） |
| Fisher/Q3 | ✅ 不做（已确认） |
| 每人 SESSION 路径 | ⏳ 待提供 |

---

## 5. 实现后将产出的文件（预期）

```
{SESSION_ROOT}/results_multimethod_compare/{subject}/
├── method_comparison_summary.csv      # 各方法准确率、F1、耗时
├── timing_per_fold.csv                # Subject × Method × Fold × sec
├── metrics_per_method_fold.csv
├── training_cv_method_report.txt      # 论文方法学说明
├── csp_knn/                           # 可选：该方法的详细输出
├── fbcsp_knn/
├── sscsp_knn/                         # 含 best_band 记录
└── eegnet/
```

---

## 6. 参考代码中已知问题（新实现会修正）

以下来自你提供的旧片段，**新脚本不应复现**：

1. `StandardScaler` 对测试集使用了 `fit_transform`，应改为 `transform`  
2. Band 搜索若使用验证/测试集选最优 band，会造成 **数据泄漏**；应在 **训练折内** 选 band  
3. 旧代码 `tmin, tmax = -0.3, 1.7` 与新需求 **0.5–2.5 s** 不一致，以新需求为准  

---

## 7. 相关文件

| 文件 | 说明 |
|------|------|
| `Fivefolds2class.py` | 当前滑窗 + 仅 EEGNet 脚本（改造基准） |
| `Test_model.py` | 四方法对比（CSP/FBCSP/SSCSP+KNN/EEGNet），固定 2 s 窗 |
| 本文档 | 需求与待提供配置清单 |
| Ma et al., IEEE TNSRE, 2023 | 复合肢体范式；CSP/FBCSP/SSCSP 频段见第 8 节 |

---

## 8. 配置填写区（请直接在此填写后发给实现者）

### 8.0 参考文献：Ma et al., TNSRE 2023（复合肢体 MI/ME）

来源：*A New Compound-Limbs Paradigm…*（Section II.B 预处理，Section II.D Fisher，Section II.E 特征与分类）

| 配置项 | 论文原文（Ma et al. 2023） | 本实验当前采用 | 是否一致 |
|--------|---------------------------|----------------|----------|
| CSP 固定频段 | **4–30 Hz** | **4–30 Hz**（见下方 `use_*`） | ✅ |
| FBCSP 子带 | **6 段**：4–8, 8–12, 12–16, 16–20, 20–24, **24–28 Hz**（无 28–32） | 同论文 | ✅ |
| FBCSP 特征选择 | 每 band CSP **4** 维 → 共 24 维 → **MIBIF 选 4** | 同论文 | ✅ |
| SSCSP 1 Hz 扫描 | **1–30 Hz**，步进 1 Hz → **29** 个 band（1–2, 2–3, …, 29–30） | 同论文 | ✅ |
| 分类时间窗 | cue 后 **1.0–4.0 s** | **0.5–2.5 s** | ⚠️ 有意不同，论文中需说明 |
| 预处理带通 | **1–30 Hz** | 见 `use_broad_bandpass` | ⏳ |
| 采样率 | **512 Hz** | **128 Hz** | ⚠️ 需说明 |
| 交叉验证 | **10-fold** stratified CV | **5-fold** + 20% hold-out | ⚠️ 需说明 |
| 分类器 | SVM、KNN、RF | **仅 KNN** | ⚠️ 需说明 |
| 电极数 | **56** 导 | **59** 导 | ⚠️ 需说明 |

下方 YAML 中 **`paper_*`** 为论文值（注释/对照）；**`use_*`** 为脚本实际使用的值。若与论文一致，保持 `use_* = paper_*` 即可。

---

```yaml
# =============================================================================
# 配置填写区 — 多方法对比实验（CSP / FBCSP / SSCSP+KNN / EEGNet）
# 论文对照: Ma et al., IEEE TNSRE, 2023, Section II.E
# =============================================================================

# --- 被试与路径（⏳ 待填）---
SUB_name:
  - 待填

SHUJU_ROOT: D:\laboratory_zmm\MotorImagery\shuju
路径模板: "{SHUJU_ROOT}/{subject}/{subject}/{session}/fifdata"
SESSION_FOLDER: 待填   # 若每人不同: {lzy: "12_24_16_26", zjq: "..."}

LLRA_file: S1_1_59chs_-epo.fif
RLLA_file: S1_2_59chs_-epo.fif

# --- 通道（已确认：不 drop）---
# paper_n_channels: 56
use_n_channels: 59
use_drop_channels: false      # 不删除任何电极
use_drop_channel_list: []

# --- 统一预处理（先统一，再分方法）---
# paper_resample_hz: 512
# paper_broad_bandpass: [1, 30]
use_resample_hz: 128
use_broad_bandpass: [1, 30]    # 建议与 Ma et al. 一致；实现时在分 band 前做一次
use_notch_50hz: false          # 论文未写陷波；按你数据情况改
use_average_reference: false   # 论文: common average reference（若 FIF 已做 CAR 则 false）
use_baseline: null             # 论文 ERSP baseline: cue 前 0.5 s；分类窗见下方

# --- 分类时间窗（相对 cue onset，单位: 秒）---
# paper_crop: [1.0, 4.0]       # Ma et al.: "1 s to 4 s after the cue onset"
use_crop_tmin: 0.5             # 本实验已确认
use_crop_tmax: 2.5             # 固定 2 s，不做滑窗

# --- CSP 固定频段（传统 CSP）---
# paper_csp_fixed_band: [4, 30]   # "filtered from 4 Hz to 30 Hz"
use_csp_fixed_band: [4, 30]

# --- FBCSP 子带（Filter Bank CSP）---
# paper_fbcsp_bands: 6 段，4×6=24 特征，MIBIF 选 4；无 28-32 Hz
# paper_fbcsp_bands:
#   - [4, 8]
#   - [8, 12]
#   - [12, 16]
#   - [16, 20]
#   - [20, 24]
#   - [24, 28]
use_fbcsp_bands:
  - [4, 8]
  - [8, 12]
  - [12, 16]
  - [16, 20]
  - [20, 24]
  - [24, 28]

# paper_fbcsp_n_components_per_band: 4
# paper_fbcsp_mibif_select_k: 4    # "best four features from 4*6=24"
use_fbcsp_n_components_per_band: 4
use_fbcsp_mibif_select_k: 4
use_fbcsp_feature_selector: mutual_info_classif   # MIBIF 实现

# --- SSCSP 1 Hz 扫描（Subject-Specific CSP）---
# paper_sscsp_1hz: "1 Hz interval from 1 Hz to 30 Hz" → 29 bands
# paper_sscsp_bands: [1-2], [2-3], ..., [29-30]
use_sscsp_1hz_start: 1
use_sscsp_1hz_end: 30          # 不含 30；最后一段为 [29, 30]
use_sscsp_n_bands: 29          # = end - start
# 等价 numpy: freq_edges = range(1, 31, 1) → pairs (i, i+1)

# paper_sscsp_band_selection: 各 1 Hz band 上 CSP+分类，取准确率最高 band
use_sscsp_band_selection_metric: knn_accuracy   # 论文还试了 SVM/RF
use_sscsp_band_search_on: train_fold_only       # 避免泄漏，不用 test 选 band

# --- CSP / SSCSP 共用 ---
use_csp_n_components: 4        # 论文 FBCSP 段明确每 band 4 维；CSP/SSCSP 沿用
use_sscsp_select_k_best: 4     # 你旧代码 SelectKBest k=4；论文 SSCSP 段未写死，可改

# --- 分类器 ---
# paper_classifiers: [SVM, KNN, RF]
use_classifier: KNN
use_knn_n_neighbors: [3, 4, 5]
use_knn_grid_search: true
use_standard_scaler: true      # 论文 pipeline 含标准化；test 仅 transform

# --- EEGNet（论文未使用；本实验扩展对比）---
use_eegnet_epochs: 50          # Keras training epochs
use_eegnet_batch_size: 32
use_eegnet_learning_rate: 0.001
use_eegnet_samples: 256          # 2 s @ 128 Hz = (2.5-0.5)*128

# --- Fisher / Q3（Ma et al. Section II.D）---
# 已确认: 本实验不实现 Fisher score 与 Q3 通道分析
use_fisher_enabled: false

# --- 交叉验证 ---
# paper_cv: 10-fold stratified cross-validation
use_train_ratio: 0.8           # 20% 独立 hold-out test（论文无单独 hold-out 描述）
use_n_splits: 5
use_random_state: 42
use_multi_subject_pooled: false   # subject-specific，不合并多被试

# --- 输出 ---
use_results_dir_name: results_multimethod_compare
use_save_models: true
use_record_timing: true        # 含 SSCSP band 搜索时间
use_timing_includes_band_search: true
```

### 8.1 频段参数速查（复制用）

**CSP（固定）：** `4–30 Hz`

**FBCSP（6 段）：** `4–8 | 8–12 | 12–16 | 16–20 | 20–24 | 24–28 Hz` → CSP×4 → MIBIF 选 4

**SSCSP（29 段，1 Hz 宽）：** `1–2, 2–3, 3–4, …, 28–29, 29–30 Hz` → 每段 CSP+KNN → 选准确率最高 band

### 8.2 仍须你手动修改的项

- [ ] `SUB_name` 与每名被试 `SESSION_FOLDER`  
- [x] `use_n_channels: 59`，`use_drop_channels: false`  
- [ ] `use_broad_bandpass`、`use_notch_50hz`、`use_average_reference`（是否与 Ma et al. 完全一致）  
- [ ] 是否在论文 Methods 中说明与 Ma et al. 的差异：时间窗 0.5–2.5 s、128 Hz、5-fold+hold-out、仅 KNN、59 导、**未做 Fisher/Q3 分析**  

---

## 9. 论文方法学报告要求（Reviewer / Journal Checklist）

> **原文要求：**  
> *Details regarding the training process should be clearly reported, including training set size, training time, and variability across multiple training runs. It should also be clarified whether the offline model was trained using data from multiple subjects. If so, the implementation of cross-validation in the offline evaluation needs to be explicitly described.*

本节说明：**论文里必须写清楚什么**、**本实验设计如何回应**、**脚本会自动输出什么**、以及 **Methods 英文模板**。

### 9.1 必须报告的四类信息

| 报告项 | 含义 | 本实验（已确认设计） | 脚本/文件来源 |
|--------|------|----------------------|---------------|
| **Training set size** | 每个模型实际用了多少 trial（及每 trial 样本形状） | 合并两类后总 trial 数 N；训练 hold-out 约 80%×N；每折 fit 用约 64%×N；测试 20%×N | `training_cv_method_report.txt`：`n_epochs_all`, `n_train_epochs`, `n_test_epochs`；`fold_train_sizes_and_time.csv` |
| **Training time** | 训练耗时（硬件与计时范围需说明） | 每被试 × 每方法 × 每折 wall-clock（秒）；EEGNet 含 50 Keras epochs；CSP 类含滤波+fit+predict | `timing_per_fold.csv`, `method_comparison_summary.csv` |
| **Variability across multiple training runs** | 多次训练/折间结果波动 | **5 折 CV**：报告 mean ± SD（准确率、F1 等）；若需「多次随机初始化」可对 EEGNet 额外跑多个 `random_state` / 多次 fit | 各折指标 CSV；论文中写 *e.g. 72.5 ± 4.3%* |
| **Multi-subject or not + CV** | 是否多被试混合训练；若混合，CV 如何防止泄漏 | **当前：subject-specific**，每名被试**单独**训练，**不**合并多被试数据 | 报告字段：`MULTI_SUBJECT_OFFLINE = False`；见 9.3 |

### 9.2 本实验应如何在论文中表述（中文要点）

**被试与训练范围**

- 明确写：**离线模型为 subject-specific（within-subject）训练**，每个被试仅使用该被试自己的 MI trial，**未**将多名被试 EEG 合并训练同一模型。
- 若将来改为 multi-subject：必须改口并说明 CV（例如 **GroupKFold 按被试分组**，或 **leave-one-subject-out**），否则同一被试 trial 会同时出现在训练与测试折，结果不可信。

**训练集规模（每个被试单独报告，或给范围）**

建议至少报告：

```
Total trials per subject:        N_total  (class A: n_A, class B: n_B)
Hold-out test set (20%):         N_test
Training pool (80%):             N_train
Per CV fold — training trials:   ≈ 0.8 × N_train  (4/5 of training pool)
Per CV fold — validation trials: ≈ 0.2 × N_train  (1/5 of training pool)
Samples per trial:               59 channels × 256 time points (2 s @ 128 Hz)
```

**训练时间**

- 报告 **硬件**（GPU 型号 / CPU、RAM）与 **软件**（Python、TensorFlow、MNE、scikit-learn 版本）。
- 区分方法：CSP/FBCSP/SSCSP 为 **单次 pipeline fit**；EEGNet 为 **50 training epochs**。
- 建议报告：**每被试每种方法的 total training time（5 折之和）** 及 **每折均值 ± SD**，并注明 SSCSP 是否 **包含 1 Hz band 搜索时间**。

**变异性（variability）**

- **折间变异性（必需）**：5 折测试集准确率 **mean ± SD**（每种方法、每个被试）。
- **多次独立训练（可选，EEGNet 常做）**：固定划分，换 `random_seed` 或权重初始化重复训练 R 次，报告 R 次 mean ± SD；若只做 1 次 5-fold，在文中写 *variability was assessed via 5-fold cross-validation* 即可。
- **禁止**只报一个 fold 或只报最优折。

**交叉验证（必须 explicit）**

本实验（单被试、固定 2 s 窗）建议描述为：

```
Two-level evaluation per subject:
(1) Stratified hold-out: 80% training pool / 20% independent test set (random_state=42).
(2) On the training pool only: 5-fold stratified CV (StratifiedKFold, shuffle=True, random_state=42).
Each fold: model fit on 4/5 of the training pool, validated on the remaining 1/5;
final metrics reported on the held-out 20% test set (same test set for all 5 folds).
Trial-level splits — not subject-level — because training is subject-specific.
```

**SSCSP / FBCSP 额外一句（避免泄漏）**

```
Subject-specific band selection (SSCSP) and feature selection (FBCSP) were performed
using training-fold data only; the held-out test set was not used for band or hyperparameter selection.
```

### 9.3 两种训练模式对照（写论文时选一种）

| 模式 | 描述 | 论文中 CV 写法 | 本 README 默认 |
|------|------|----------------|----------------|
| **Subject-specific（within-subject）** | 每人一个模型，只用本人数据 | StratifiedKFold **按 trial 分层**；说明 *not leave-one-subject-out* | ✅ 是 |
| **Multi-subject pooled** | 多名被试 trial 合并训练一个模型 | **必须** GroupKFold / LOSO，按 **被试 ID** 分组 | ❌ 否 |

当前 `Fivefolds2class.py` 中 `MULTI_SUBJECT_OFFLINE = len(SUB_name) > 1` 仅表示**循环多个被试**，**不是**把多被试数据 merge 进同一矩阵；论文中应写清 **separate model per subject**。

### 9.4 Methods 英文模板（可直接改数字填入）

**Paragraph A — Training scope & dataset size**

> Offline decoders were trained in a **subject-specific** manner: for each participant, only EEG trials from that participant were used, and **no cross-subject data** were pooled into a single model. After merging the two binary MI conditions, each participant contributed **N_total** trials (**n_A** vs **n_B**). We applied a stratified **80/20** split into a training pool (**N_train** trials) and an independent test set (**N_test** trials; fixed with `random_state = 42`). Each trial was a **2 s** segment (**0.5–2.5 s** relative to cue onset) with **59** channels resampled to **128 Hz** (**256** samples).

**Paragraph B — Cross-validation**

> Hyperparameter tuning and cross-validation were performed **only on the training pool**. We used **5-fold stratified cross-validation** (`StratifiedKFold`, `shuffle=True`, `random_state=42`), preserving class proportions in each fold. In each fold, the model was fit on **80%** of the training pool and validated on the remaining **20%**. Performance on the **independent 20% test set** was computed for every fold using the same held-out trials; we report **mean ± standard deviation** across the five folds. Because decoding was subject-specific, folds were split at the **trial** level rather than the **subject** level.

**Paragraph C — Training time & variability**

> Training wall-clock time was recorded per fold and averaged across folds for each method and participant (**CPU/GPU: [fill in]**). Traditional pipelines (CSP, FBCSP, SSCSP with KNN) involved a **single fit** per fold (plus band search for SSCSP), whereas EEGNet was trained for **50 epochs** (batch size **32**, Adam **lr=0.001**). **Variability** was quantified as the standard deviation of test-set accuracy across the five CV folds. **[Optional]** EEGNet was additionally repeated **R** times with different weight initializations (`random_state` ∈ {…}) to assess run-to-run variability.

**Paragraph D — If multi-subject in future (only if applicable)**

> When training across **S** subjects, we used **[GroupKFold / leave-one-subject-out]** cross-validation so that **all trials from a given participant** appeared exclusively in either the training or the test fold, preventing subject-level leakage.

### 9.5 脚本必须自动写入报告的内容（实现 checklist）

新脚本 `training_cv_method_report.txt` / CSV 应至少包含：

- [ ] `N_total`, `N_train`, `N_test`, 各类别 trial 数  
- [ ] 是否 multi-subject pooled（布尔 + 文字说明）  
- [ ] CV 类型：`StratifiedKFold`, `n_splits=5`, `random_state=42`  
- [ ] 每 fold：`n_train_windows`, `n_val_windows`, `train_time_sec`  
- [ ] 每 method：5 折 test accuracy 列表、mean、std  
- [ ] 每 method：total / mean training time  
- [ ] 硬件环境占位：`platform`, `GPU`, package versions（可选 `pip freeze` 摘要）  
- [ ] EEGNet：`epochs=50`, `batch_size`, optimizer  
- [ ] SSCSP：选中的 subject-specific band；band 搜索是否仅在 train 内  

### 9.6 常见审稿意见与回应

| 审稿质疑 | 建议回应 |
|----------|----------|
| 训练集多大？ | 给 Table：Subject × N_train × N_test × class balance |
| 是否用了多被试混合训练？ | 明确 **No**（subject-specific）或说明 GroupKFold |
| 变异性只报一个数？ | 补 5-fold mean ± SD；EEGNet 可补 multi-seed |
| 测试集是否参与调参？ | 说明 test 仅用于最终评估；SSCSP band 在 train 内选 |
| 训练时间不可比？ | 注明 EEGNet 含 50 epochs；CSP 含 band 搜索；同硬件计时 |

---

## 10. 下一步

1. 填写 **第 8 节配置填写区**（至少：被试列表、路径、CSP 固定频段）  
2. 确认论文采用 **subject-specific** 表述（见第 9 节模板）  
3. 在 Agent 模式下请求实现：基于 `Fivefolds2class.py` 改造或新建 `Fivefolds2class_multimethod.py`  

填写完成后，可将本文件路径或填写内容直接发给开发者，无需重复口述需求。
