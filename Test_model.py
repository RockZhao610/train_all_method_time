# -*- coding: utf-8 -*-
"""
多方法对比：CSP+KNN / FBCSP+KNN / SSCSP+KNN / EEGNet
固定 2 s 窗，被试-specific 起点 tmin=BestTps+0.5（EEGNet 时间点搜索），四方法共用同一窗。
80/20 hold-out + 5-fold CV。

数据路径: {SHUJU_ROOT}/{被试}/{被试}/{session}/fifdata/
批处理: BATCH_JOBS 列表；条件文件: FILES_CONDITIONS
配置说明见 README.md
"""
import os
import time
import platform
from datetime import datetime
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import joblib
import mne
import numpy as np
import pandas as pd
import tensorflow as tf
from mne import concatenate_epochs
from mne.decoding import CSP
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras.constraints import max_norm
from tensorflow.keras.layers import (
    Activation,
    AveragePooling2D,
    BatchNormalization,
    Conv2D,
    Dense,
    DepthwiseConv2D,
    Dropout,
    Flatten,
    Input,
    SeparableConv2D,
)
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical

# 若 EEGNet 仍报 unseen labels: [0]，说明 Spyder 未重载本文件 → Kernel → Restart 后再跑
SCRIPT_VERSION = "2025-06-07-subject-besttps-window"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")


# =============================================================================
# 路径与批处理
# 数据: {SHUJU_ROOT}/{subject_id}/{subject_id}/{session_id}/{FIF_SUBFOLDER}/
# 本地运行: 设置环境变量 MI_DATA_ROOT，或修改下方默认占位路径
# =============================================================================
_DEFAULT_DATA_ROOT = os.path.join(os.path.expanduser("~"), "mi_data")
SHUJU_ROOT = os.environ.get("MI_DATA_ROOT", _DEFAULT_DATA_ROOT)
FIF_SUBFOLDER = "fifdata"


BATCH_JOBS = [
    ("subj01", "sess01"),   # S1
    ("subj02", "sess01"),   # S2
    ("subj03", "sess01"),   # S3
    ("subj04", "sess01"),   # S4
    ("subj05", "sess01"),   # S5
    ("subj07", "sess01"),   # S7
    ("subj08", "sess01"),   # S8
    ("subj11", "sess01"),   # S11
]

# EEGNet 逐被试时间点搜索 BestTps；解码窗起点 tmin = BestTps + CROP_TMIN_OFFSET，窗长 WINDOW_LENGTH_SEC
WINDOW_LENGTH_SEC = 2.0
CROP_TMIN_OFFSET = 0.5

S_LABEL_BEST_TPS: Dict[str, float] = {
    "S1": 0.8,
    "S2": 0.6,
    "S3": 0.5,
    "S4": 0.7,
    "S5": 0.8,
    "S6": 0.5,
    "S7": 0.5,
    "S8": -0.2,
    "S9": 0.1,
    "S10": 0.8,
    "S11": -0.1,
}

SUBJECT_S_LABEL: Dict[str, str] = {
    "subj01": "S1",
    "subj02": "S2",
    "subj03": "S3",
    "subj04": "S4",
    "subj05": "S5",
    "subj07": "S7",
    "subj08": "S8",
    "subj11": "S11",
}

FILES_CONDITIONS = {
    "S1_1_59chs_-epo.fif": "LLRA",
    "S1_2_59chs_-epo.fif": "RLLA",
}

# =============================================================================
# 方法开关
#   EEGNET_ONLY = True  → 只跑 EEGNet（跳过 CSP / FBCSP / SSCSP，大幅省时）
#   EEGNET_ONLY = False → 跑 RUN_METHODS 里列出的方法（默认四方法全开）
# =============================================================================
EEGNET_ONLY = True

ALL_METHODS = ("CSP_KNN", "FBCSP_KNN", "SSCSP_KNN", "EEGNet")
RUN_METHODS = ALL_METHODS


@dataclass
class Config:
    shuju_root: str = SHUJU_ROOT
    fif_subfolder: str = FIF_SUBFOLDER
    batch_jobs: List[Tuple[str, str]] = field(default_factory=lambda: list(BATCH_JOBS))
    files_conditions: Dict[str, str] = field(default_factory=lambda: dict(FILES_CONDITIONS))

    n_channels: int = 59
    resample_hz: int = 128
    broad_bandpass: Tuple[float, float] = (1.0, 30.0)
    apply_car: bool = False
    window_length_sec: float = WINDOW_LENGTH_SEC

    csp_band: Tuple[float, float] = (4.0, 30.0)
    fbcsp_bands: List[Tuple[float, float]] = field(
        default_factory=lambda: [
            (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 28),
        ]
    )
    sscsp_hz_start: int = 1
    sscsp_hz_end: int = 30

    csp_n_components: int = 4
    select_k: int = 4
    fbcsp_select_k: int = 4
    knn_neighbors: List[int] = field(default_factory=lambda: [3, 4, 5])

    train_ratio: float = 0.8
    n_splits: int = 5
    random_state: int = 42

    eegnet_epochs: int = 50
    eegnet_batch_size: int = 32
    eegnet_lr: float = 0.001

    results_dir_name: str = "results_multimethod_compare"
    save_models: bool = True

    eegnet_only: bool = EEGNET_ONLY
    run_methods: Tuple[str, ...] = RUN_METHODS


CFG = Config()
METHODS = ALL_METHODS
RESULT_DECIMALS = 2


def get_run_methods() -> Tuple[str, ...]:
    if CFG.eegnet_only:
        return ("EEGNet",)
    methods = tuple(CFG.run_methods)
    if not methods:
        raise ValueError("run_methods 为空，请至少配置一种方法")
    unknown = set(methods) - set(ALL_METHODS)
    if unknown:
        raise ValueError(f"未知方法: {sorted(unknown)}；可选 {ALL_METHODS}")
    return methods

METRIC_FLOAT_COLS = (
    "val_accuracy",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "train_pipeline_sec",
    "test_acc_mean_pct",
    "test_acc_std_pct",
    "val_acc_mean_pct",
    "train_time_mean_sec",
    "train_time_total_sec",
    "train_time_std_sec",
    "subject_wall_sec",
    "pipeline_sum_sec",
    "overhead_sec",
    "method_pipeline_total_sec",
    "project_wall_sec",
    "best_tps",
    "crop_tmin",
    "crop_tmax",
)


def round_result_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in METRIC_FLOAT_COLS:
        if col in out.columns:
            out[col] = out[col].round(RESULT_DECIMALS)
    return out


def get_session_root(subject: str, session: str) -> str:
    return os.path.join(CFG.shuju_root, subject, subject, session)


def get_data_dir(subject: str, session: str) -> str:
    root = get_session_root(subject, session)
    return os.path.join(root, CFG.fif_subfolder) if CFG.fif_subfolder else root


def make_run_timestamp() -> str:
    """运行时间戳：ddhhss（日-时-秒，各两位）。"""
    return datetime.now().strftime("%d%H%S")


def get_results_dir(subject: str, session: str, run_stamp: str) -> str:
    dir_name = f"{CFG.results_dir_name}_{run_stamp}"
    return os.path.join(get_session_root(subject, session), dir_name)


def format_duration(sec: float) -> str:
    sec = round(float(sec), RESULT_DECIMALS)
    if sec >= 3600:
        return f"{sec:.2f} s ({sec / 3600:.2f} h)"
    if sec >= 60:
        minutes, seconds = divmod(sec, 60)
        return f"{sec:.2f} s ({int(minutes)} min {seconds:.2f} s)"
    return f"{sec:.2f} s"


def get_batch_results_dir(run_stamp: str) -> str:
    return os.path.join(CFG.shuju_root, f"{CFG.results_dir_name}_{run_stamp}")


def get_subject_window(subject: str) -> dict:
    """被试-specific 2 s 窗：tmin=BestTps+0.5，四方法共用。"""
    if subject not in SUBJECT_S_LABEL:
        raise ValueError(
            f"被试 {subject} 未在 SUBJECT_S_LABEL 中配置（需映射到 S1–S11 及 BestTps）"
        )
    s_label = SUBJECT_S_LABEL[subject]
    best_tps = S_LABEL_BEST_TPS[s_label]
    crop_tmin = round(best_tps + CROP_TMIN_OFFSET, RESULT_DECIMALS)
    crop_tmax = round(crop_tmin + CFG.window_length_sec, RESULT_DECIMALS)
    return {
        "s_label": s_label,
        "best_tps": best_tps,
        "crop_tmin": crop_tmin,
        "crop_tmax": crop_tmax,
    }


def split_epochs_by_category(epochs, labels, train_size=0.8, random_state=42):
    train_idx, test_idx = train_test_split(
        np.arange(len(epochs)),
        stratify=labels,
        train_size=train_size,
        test_size=1.0 - train_size,
        random_state=random_state,
    )
    return epochs[train_idx], epochs[test_idx]


def epochs_to_xy(epochs: mne.Epochs) -> Tuple[np.ndarray, np.ndarray]:
    return epochs.get_data(), epochs.events[:, -1]


def bandpass_trials(X: np.ndarray, sfreq: float, fmin: float, fmax: float) -> np.ndarray:
    return mne.filter.filter_data(
        np.asarray(X, dtype=np.float64),
        sfreq,
        l_freq=fmin,
        h_freq=fmax,
        verbose=False,
    )


def normalize_per_trial(X: np.ndarray) -> np.ndarray:
    out = np.zeros_like(X)
    for i in range(X.shape[0]):
        for c in range(X.shape[1]):
            ch = X[i, c, :]
            lo, hi = ch.min(), ch.max()
            out[i, c, :] = 2 * (ch - lo) / (hi - lo) - 1 if hi > lo else ch
    return out


def load_preprocess_subject(subject: str, session: str) -> Tuple[mne.Epochs, float, dict]:
    win = get_subject_window(subject)
    data_dir = get_data_dir(subject, session)
    epoch_list = []
    for fname, condition in CFG.files_conditions.items():
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(
                f"被试 {subject} session {session}: 缺少 {condition} 文件 {fpath}"
            )
        epoch_list.append(mne.read_epochs(fpath, verbose=False))
    epochs = concatenate_epochs(epoch_list)
    if win["crop_tmin"] < float(epochs.tmin) or win["crop_tmax"] > float(epochs.tmax):
        raise ValueError(
            f"被试 {subject} ({win['s_label']}): 请求窗 [{win['crop_tmin']}, {win['crop_tmax']}] s "
            f"超出 epoch 范围 [{epochs.tmin}, {epochs.tmax}] s"
        )
    epochs = epochs.crop(tmin=win["crop_tmin"], tmax=win["crop_tmax"])
    epochs.filter(*CFG.broad_bandpass, verbose=False)
    if CFG.apply_car:
        epochs = epochs.set_eeg_reference("average", verbose=False)
    epochs = epochs.resample(CFG.resample_hz, verbose=False)
    sfreq = float(epochs.info["sfreq"])
    n_ch = epochs.get_data().shape[1]
    if n_ch != CFG.n_channels:
        raise ValueError(f"被试 {subject}: 通道数 {n_ch} != 配置 {CFG.n_channels}")
    return epochs, sfreq, win


def sscsp_band_list() -> List[Tuple[float, float]]:
    return [(i, i + 1) for i in range(CFG.sscsp_hz_start, CFG.sscsp_hz_end)]


def eval_predictions(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def fit_knn(X_train: np.ndarray, y_train: np.ndarray) -> GridSearchCV:
    counts = np.bincount(y_train)
    min_class = int(counts.min()) if len(counts) else 2
    cv = max(2, min(3, min_class))
    clf = GridSearchCV(
        KNeighborsClassifier(),
        {"n_neighbors": CFG.knn_neighbors},
        cv=cv,
    )
    clf.fit(X_train, y_train)
    return clf


class CspKnnModel:
    """单频段 CSP + SelectKBest + Scaler + KNN。"""

    def __init__(self, fmin: float, fmax: float, sfreq: float, select_k: int):
        self.fmin = fmin
        self.fmax = fmax
        self.sfreq = sfreq
        self.select_k = select_k
        self.csp: Optional[CSP] = None
        self.selector: Optional[SelectKBest] = None
        self.scaler: Optional[StandardScaler] = None
        self.knn: Optional[GridSearchCV] = None

    def _filter(self, X: np.ndarray) -> np.ndarray:
        return bandpass_trials(X, self.sfreq, self.fmin, self.fmax)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "CspKnnModel":
        Xf = self._filter(X_train)
        self.csp = CSP(
            n_components=CFG.csp_n_components,
            reg=None,
            log=True,
            norm_trace=False,
            cov_est="epoch",
        )
        feat = self.csp.fit_transform(Xf, y_train)
        k = min(self.select_k, feat.shape[1])
        self.selector = SelectKBest(mutual_info_classif, k=k)
        feat = self.selector.fit_transform(feat, y_train)
        self.scaler = StandardScaler()
        feat = self.scaler.fit_transform(feat)
        self.knn = fit_knn(feat, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xf = self._filter(X)
        feat = self.csp.transform(Xf)
        feat = self.selector.transform(feat)
        feat = self.scaler.transform(feat)
        return self.knn.predict(feat)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(accuracy_score(y, self.predict(X)))


class FbcspKnnModel:
    """多子带 CSP 特征拼接 + MIBIF 选 k + KNN。"""

    def __init__(self, bands: List[Tuple[float, float]], sfreq: float):
        self.bands = bands
        self.sfreq = sfreq
        self.csps: List[CSP] = []
        self.selector: Optional[SelectKBest] = None
        self.scaler: Optional[StandardScaler] = None
        self.knn: Optional[GridSearchCV] = None

    def _band_features(self, X: np.ndarray, fit: bool, y=None) -> np.ndarray:
        parts = []
        self.csps = []
        for fmin, fmax in self.bands:
            Xb = bandpass_trials(X, self.sfreq, fmin, fmax)
            csp = CSP(
                n_components=CFG.csp_n_components,
                reg=None,
                log=True,
                norm_trace=False,
                cov_est="epoch",
            )
            if fit:
                parts.append(csp.fit_transform(Xb, y))
            else:
                parts.append(csp.transform(Xb))
            self.csps.append(csp)
        return np.hstack(parts)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "FbcspKnnModel":
        feat = self._band_features(X_train, fit=True, y=y_train)
        k = min(CFG.fbcsp_select_k, feat.shape[1])
        self.selector = SelectKBest(mutual_info_classif, k=k)
        feat = self.selector.fit_transform(feat, y_train)
        self.scaler = StandardScaler()
        feat = self.scaler.fit_transform(feat)
        self.knn = fit_knn(feat, y_train)
        return self

    def _transform(self, X: np.ndarray) -> np.ndarray:
        parts = []
        for csp, (fmin, fmax) in zip(self.csps, self.bands):
            Xb = bandpass_trials(X, self.sfreq, fmin, fmax)
            parts.append(csp.transform(Xb))
        feat = np.hstack(parts)
        feat = self.selector.transform(feat)
        return self.scaler.transform(feat)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.knn.predict(self._transform(X))

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(accuracy_score(y, self.predict(X)))


def select_sscsp_band(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    sfreq: float,
) -> Tuple[Tuple[float, float], float]:
    """在训练折内遍历 1 Hz band，用验证折准确率选 subject-specific band。"""
    best_band = sscsp_band_list()[0]
    best_acc = -1.0
    for band in sscsp_band_list():
        model = CspKnnModel(band[0], band[1], sfreq, CFG.select_k)
        model.fit(X_train, y_train)
        acc = model.score(X_val, y_val)
        if acc > best_acc:
            best_acc = acc
            best_band = band
    return best_band, best_acc


def build_eegnet(n_classes: int, n_ch: int, n_samples: int) -> Model:
    dropout = Dropout
    inp = Input(shape=(n_ch, n_samples, 1))
    kern = min(64, n_samples)
    x = Conv2D(8, (1, kern), padding="same", use_bias=False)(inp)
    x = BatchNormalization()(x)
    x = DepthwiseConv2D(
        (n_ch, 1), use_bias=False, depth_multiplier=2, depthwise_constraint=max_norm(1.0)
    )(x)
    x = BatchNormalization()(x)
    x = Activation("elu")(x)
    x = AveragePooling2D((1, 4))(x)
    x = dropout(0.5)(x)
    x = SeparableConv2D(16, (1, 16), use_bias=False, padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("elu")(x)
    x = AveragePooling2D((1, 8))(x)
    x = dropout(0.5)(x)
    x = Flatten()(x)
    x = Dense(n_classes, kernel_constraint=max_norm(0.25))(x)
    out = Activation("softmax")(x)
    model = Model(inp, out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=CFG.eegnet_lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def run_fold_csp_knn(
    X_train, y_train, X_val, y_val, X_test, y_test, sfreq
) -> Tuple[dict, dict, float, Optional[CspKnnModel]]:
    t0 = time.perf_counter()
    model = CspKnnModel(CFG.csp_band[0], CFG.csp_band[1], sfreq, CFG.select_k)
    model.fit(X_train, y_train)
    val_m = eval_predictions(y_val, model.predict(X_val))
    test_m = eval_predictions(y_test, model.predict(X_test))
    return val_m, test_m, time.perf_counter() - t0, model


def run_fold_fbcsp_knn(
    X_train, y_train, X_val, y_val, X_test, y_test, sfreq
) -> Tuple[dict, dict, float, Optional[FbcspKnnModel]]:
    t0 = time.perf_counter()
    model = FbcspKnnModel(CFG.fbcsp_bands, sfreq)
    model.fit(X_train, y_train)
    val_m = eval_predictions(y_val, model.predict(X_val))
    test_m = eval_predictions(y_test, model.predict(X_test))
    return val_m, test_m, time.perf_counter() - t0, model


def run_fold_sscsp_knn(
    X_train, y_train, X_val, y_val, X_test, y_test, sfreq
) -> Tuple[dict, dict, float, Optional[CspKnnModel], Tuple[float, float]]:
    t0 = time.perf_counter()
    best_band, _ = select_sscsp_band(X_train, y_train, X_val, y_val, sfreq)
    model = CspKnnModel(best_band[0], best_band[1], sfreq, CFG.select_k)
    model.fit(X_train, y_train)
    val_m = eval_predictions(y_val, model.predict(X_val))
    test_m = eval_predictions(y_test, model.predict(X_test))
    elapsed = time.perf_counter() - t0
    return val_m, test_m, elapsed, model, best_band


def run_fold_eegnet(
    X_train, y_train, X_val, y_val, X_test, y_test, n_classes: int
) -> Tuple[dict, dict, float, Optional[Model]]:
    t0 = time.perf_counter()
    n_ch, n_samples = X_train.shape[1], X_train.shape[2]

    def prep(X, y_enc):
        # y_enc 已是 LabelEncoder 后的 0/1，不可再 le.transform
        Xn = normalize_per_trial(X)[..., np.newaxis]
        Y = to_categorical(y_enc, num_classes=n_classes)
        return Xn, Y

    X_tr, Y_tr = prep(X_train, y_train)
    X_va, Y_va = prep(X_val, y_val)
    X_te, _ = prep(X_test, y_test)

    model = build_eegnet(n_classes, n_ch, n_samples)
    with tf.device("/CPU:0" if not tf.config.list_physical_devices("GPU") else "/GPU:0"):
        model.fit(
            X_tr,
            Y_tr,
            epochs=CFG.eegnet_epochs,
            batch_size=CFG.eegnet_batch_size,
            validation_data=(X_va, Y_va),
            verbose=0,
        )
        pred = np.argmax(model.predict(X_va, verbose=0), axis=1)
        val_m = eval_predictions(y_val, pred)
        pred = np.argmax(model.predict(X_te, verbose=0), axis=1)
        test_m = eval_predictions(y_test, pred)
    return val_m, test_m, time.perf_counter() - t0, model


def write_method_report(
    subject: str,
    session: str,
    save_dir: str,
    run_stamp: str,
    n_total: int,
    n_train: int,
    n_test: int,
    class_counts: dict,
    summary_df: pd.DataFrame,
    timing_df: pd.DataFrame,
    subject_runtime: Optional[dict] = None,
    subject_window: Optional[dict] = None,
):
    condition_files = ", ".join(
        f"{cond}={fname}" for fname, cond in CFG.files_conditions.items()
    )
    lines = [
        "======== 多方法离线训练记录（subject-specific）========",
        f"Subject: {subject}",
        f"Session: {session}",
        f"Results dir: {save_dir}",
        f"Run timestamp (ddhhss): {run_stamp}",
        f"Multi-subject pooled training: No",
        f"Data dir: {get_data_dir(subject, session)}",
        f"Conditions: {condition_files}",
        f"Paper label: {subject_window['s_label'] if subject_window else 'N/A'}",
        f"BestTps: {subject_window['best_tps'] if subject_window else 'N/A'}",
        (
            f"Time window: {subject_window['crop_tmin']}–{subject_window['crop_tmax']} s "
            f"(2 s, tmin=BestTps+{CROP_TMIN_OFFSET}, methods: {', '.join(get_run_methods())})"
            if subject_window
            else "Time window: N/A"
        ),
        f"Channels: {CFG.n_channels} (no drop)",
        f"Broad bandpass: {CFG.broad_bandpass} Hz; resample: {CFG.resample_hz} Hz",
        f"CSP band: {CFG.csp_band}; FBCSP bands: {CFG.fbcsp_bands}",
        f"SSCSP: 1 Hz bands {CFG.sscsp_hz_start}–{CFG.sscsp_hz_end} ({len(sscsp_band_list())} bands)",
        f"Hold-out: {CFG.train_ratio:.0%} train / {1-CFG.train_ratio:.0%} test, random_state={CFG.random_state}",
        f"CV: StratifiedKFold n_splits={CFG.n_splits}, shuffle=True",
        f"Total trials: {n_total}; train pool: {n_train}; test: {n_test}",
        f"Class counts (all): {class_counts}",
        "",
        "--- Test accuracy mean ± std (%) per method ---",
    ]
    for method in get_run_methods():
        sub = summary_df[summary_df["method"] == method]
        if len(sub):
            lines.append(
                f"  {method}: {sub['test_acc_mean_pct'].iloc[0]:.2f} ± "
                f"{sub['test_acc_std_pct'].iloc[0]:.2f}; "
                f"train time mean {sub['train_time_mean_sec'].iloc[0]:.2f} s/fold"
            )
    if subject_runtime:
        n_m = len(get_run_methods())
        lines.extend([
            "",
            "--- Subject runtime ---",
            f"  Wall clock (whole subject): {format_duration(subject_runtime['subject_wall_sec'])}",
            f"  Pipeline sum ({n_m} methods × 5 folds): {format_duration(subject_runtime['pipeline_sum_sec'])}",
            f"  Overhead (I/O, save, etc.): {format_duration(subject_runtime['overhead_sec'])}",
        ])
    lines.extend([
        "",
        f"Platform: {platform.platform()}",
        f"TensorFlow: {tf.__version__}; MNE: {mne.__version__}",
        "Fisher/Q3: not used",
        "========================================================",
    ])
    path = os.path.join(save_dir, "training_cv_method_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"报告已写入: {path}")


def write_project_runtime_report(
    batch_dir: str,
    run_stamp: str,
    runtime_df: pd.DataFrame,
    method_runtime_df: pd.DataFrame,
    n_jobs: int,
):
    total = runtime_df[runtime_df["subject"] == "ALL"].iloc[0]
    lines = [
        "======== 整批项目运行时间 ========",
        f"Run timestamp (ddhhss): {run_stamp}",
        f"Batch dir: {batch_dir}",
        f"Subjects processed: {n_jobs}",
        "",
        "--- Total ---",
        f"  Project wall clock: {format_duration(total['project_wall_sec'])}",
        f"  Pipeline sum (all methods/folds/subjects): {format_duration(total['pipeline_sum_sec'])}",
        f"  Overhead: {format_duration(total['overhead_sec'])}",
        "",
        "--- Per subject (wall clock) ---",
    ]
    for _, row in runtime_df[runtime_df["subject"] != "ALL"].iterrows():
        lines.append(
            f"  {row['subject']} ({row['session']}): "
            f"wall {format_duration(row['subject_wall_sec'])}, "
            f"pipeline {format_duration(row['pipeline_sum_sec'])}"
        )
    lines.extend(["", "--- Per method (pipeline sum, entire project) ---"])
    for _, row in method_runtime_df.iterrows():
        lines.append(
            f"  {row['method']}: {format_duration(row['method_pipeline_total_sec'])} "
            f"({row['n_fold_runs']} fold-runs)"
        )
    lines.append("==================================")

    path = os.path.join(batch_dir, "project_runtime_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    print(f"项目运行时间报告: {path}")


def _build_fold_runners(
    X_train, y_train, X_val, y_val, X_test, y_test, sfreq, n_classes
):
    all_runners = {
        "CSP_KNN": lambda: run_fold_csp_knn(
            X_train, y_train, X_val, y_val, X_test, y_test, sfreq
        ),
        "FBCSP_KNN": lambda: run_fold_fbcsp_knn(
            X_train, y_train, X_val, y_val, X_test, y_test, sfreq
        ),
        "SSCSP_KNN": lambda: run_fold_sscsp_knn(
            X_train, y_train, X_val, y_val, X_test, y_test, sfreq
        ),
        "EEGNet": lambda: run_fold_eegnet(
            X_train, y_train, X_val, y_val, X_test, y_test, n_classes
        ),
    }
    return [(m, all_runners[m]) for m in get_run_methods()]


def run_subject(subject: str, session: str, run_stamp: str) -> Tuple[pd.DataFrame, dict]:
    t_subject = time.perf_counter()
    save_dir = get_results_dir(subject, session, run_stamp)
    os.makedirs(save_dir, exist_ok=True)

    epochs_all, sfreq, subject_window = load_preprocess_subject(subject, session)
    pd.DataFrame([subject_window]).to_csv(
        os.path.join(save_dir, "subject_window.csv"), index=False
    )
    print(
        f"  {subject_window['s_label']} BestTps={subject_window['best_tps']} → "
        f"crop [{subject_window['crop_tmin']}, {subject_window['crop_tmax']}] s"
    )
    labels_all = epochs_all.events[:, -1]
    epochs_train, epochs_test = split_epochs_by_category(
        epochs_all, labels_all, CFG.train_ratio, CFG.random_state
    )

    le = LabelEncoder()
    y_train_pool = le.fit_transform(epochs_train.events[:, -1])
    X_test, y_test_raw = epochs_to_xy(epochs_test)
    y_test = le.transform(y_test_raw)

    kfold = StratifiedKFold(
        n_splits=CFG.n_splits, shuffle=True, random_state=CFG.random_state
    )

    fold_rows = []
    summary_rows = []

    for fold, (tr_idx, va_idx) in enumerate(kfold.split(np.zeros(len(y_train_pool)), y_train_pool)):
        X_pool, _ = epochs_to_xy(epochs_train)
        X_train, X_val = X_pool[tr_idx], X_pool[va_idx]
        y_train, y_val = y_train_pool[tr_idx], y_train_pool[va_idx]

        runners = _build_fold_runners(
            X_train, y_train, X_val, y_val, X_test, y_test, sfreq, len(le.classes_)
        )

        for method, runner in runners:
            result = runner()
            val_m, test_m, elapsed = result[0], result[1], result[2]
            model = result[3]

            extra = {}
            if method == "SSCSP_KNN":
                extra["best_band_hz"] = f"{result[4][0]}-{result[4][1]}"

            fold_rows.append({
                "subject": subject,
                "session": session,
                "method": method,
                "fold": fold + 1,
                "n_train": len(y_train),
                "n_val": len(y_val),
                "n_test": len(y_test),
                "val_accuracy": round(val_m["accuracy"], RESULT_DECIMALS),
                "test_accuracy": round(test_m["accuracy"], RESULT_DECIMALS),
                "test_precision": round(test_m["precision"], RESULT_DECIMALS),
                "test_recall": round(test_m["recall"], RESULT_DECIMALS),
                "test_f1": round(test_m["f1"], RESULT_DECIMALS),
                "train_pipeline_sec": round(elapsed, RESULT_DECIMALS),
                **extra,
            })

            if CFG.save_models and model is not None:
                mdir = os.path.join(save_dir, method.lower())
                os.makedirs(mdir, exist_ok=True)
                if method == "EEGNet":
                    model.save(os.path.join(mdir, f"fold_{fold + 1}.keras"))
                else:
                    joblib.dump(model, os.path.join(mdir, f"fold_{fold + 1}.joblib"))

    fold_df = round_result_df(pd.DataFrame(fold_rows))
    fold_df.to_csv(os.path.join(save_dir, "metrics_per_method_fold.csv"), index=False)

    timing_df = round_result_df(
        fold_df[["subject", "method", "fold", "train_pipeline_sec"]].copy()
    )
    timing_df.to_csv(os.path.join(save_dir, "timing_per_fold.csv"), index=False)

    for method in get_run_methods():
        sub = fold_df[fold_df["method"] == method]
        if len(sub) == 0:
            continue
        acc = sub["test_accuracy"].values * 100
        tsec = sub["train_pipeline_sec"].values
        summary_rows.append({
            "subject": subject,
            "session": session,
            "s_label": subject_window["s_label"],
            "best_tps": subject_window["best_tps"],
            "crop_tmin": subject_window["crop_tmin"],
            "crop_tmax": subject_window["crop_tmax"],
            "method": method,
            "test_acc_mean_pct": round(float(np.mean(acc)), RESULT_DECIMALS),
            "test_acc_std_pct": round(float(np.std(acc)), RESULT_DECIMALS),
            "val_acc_mean_pct": round(float(sub["val_accuracy"].mean() * 100), RESULT_DECIMALS),
            "train_time_mean_sec": round(float(np.mean(tsec)), RESULT_DECIMALS),
            "train_time_total_sec": round(float(np.sum(tsec)), RESULT_DECIMALS),
            "train_time_std_sec": round(float(np.std(tsec)), RESULT_DECIMALS),
        })

    summary_df = round_result_df(pd.DataFrame(summary_rows))
    summary_df.to_csv(os.path.join(save_dir, "method_comparison_summary.csv"), index=False)

    pipeline_sum = round(float(fold_df["train_pipeline_sec"].sum()), RESULT_DECIMALS)
    subject_wall = round(time.perf_counter() - t_subject, RESULT_DECIMALS)
    subject_runtime = {
        "run_stamp": run_stamp,
        "subject": subject,
        "session": session,
        "subject_wall_sec": subject_wall,
        "pipeline_sum_sec": pipeline_sum,
        "overhead_sec": round(subject_wall - pipeline_sum, RESULT_DECIMALS),
        "n_method_fold_runs": len(fold_df),
    }
    round_result_df(pd.DataFrame([subject_runtime])).to_csv(
        os.path.join(save_dir, "subject_runtime.csv"), index=False
    )

    class_dict = dict(zip(*np.unique(labels_all, return_counts=True)))
    write_method_report(
        subject,
        session,
        save_dir,
        run_stamp,
        len(epochs_all),
        len(epochs_train),
        len(epochs_test),
        class_dict,
        summary_df,
        timing_df,
        subject_runtime,
        subject_window,
    )

    print(
        f"\n被试 {subject} session {session} 完成。"
        f" 耗时: wall {format_duration(subject_wall)}, "
        f"pipeline {format_duration(pipeline_sum)}"
    )
    print(f"摘要:\n{summary_df.to_string(index=False)}")
    return summary_df, subject_runtime


def main():
    print(f"Test_model.py version: {SCRIPT_VERSION}")
    methods = get_run_methods()
    print(f"运行方法: {', '.join(methods)}" + (" (EEGNET_ONLY)" if CFG.eegnet_only else ""))
    run_stamp = make_run_timestamp()
    print(f"本次运行时间戳 (ddhhss): {run_stamp}")
    batch_t0 = time.perf_counter()
    all_summaries = []
    runtime_rows = []
    all_fold_timing = []
    jobs = CFG.batch_jobs
    if not jobs:
        raise ValueError("BATCH_JOBS 为空，请至少配置一个 (subject, session)")

    for subject, session in jobs:
        print(f"\n{'='*60}\nProcessing: {subject} / {session}\n{'='*60}")
        summary_df, subject_runtime = run_subject(subject, session, run_stamp)
        all_summaries.append(summary_df)
        runtime_rows.append(subject_runtime)

    if all_summaries:
        batch_dir = get_batch_results_dir(run_stamp)
        os.makedirs(batch_dir, exist_ok=True)

        grand = round_result_df(pd.concat(all_summaries, ignore_index=True))
        out = os.path.join(batch_dir, "all_subjects_method_summary.csv")
        grand.to_csv(out, index=False)
        print(f"\n全部 job 汇总 ({len(jobs)} 个): {out}")
        print(grand.to_string(index=False))

        for subject, session in jobs:
            sub_dir = get_results_dir(subject, session, run_stamp)
            fold_path = os.path.join(sub_dir, "timing_per_fold.csv")
            if os.path.isfile(fold_path):
                all_fold_timing.append(pd.read_csv(fold_path))

        project_wall = round(time.perf_counter() - batch_t0, RESULT_DECIMALS)
        pipeline_total = round(
            sum(row["pipeline_sum_sec"] for row in runtime_rows), RESULT_DECIMALS
        )
        runtime_df = round_result_df(pd.DataFrame(runtime_rows))
        runtime_df = pd.concat(
            [
                runtime_df,
                pd.DataFrame([{
                    "run_stamp": run_stamp,
                    "subject": "ALL",
                    "session": "",
                    "subject_wall_sec": project_wall,
                    "pipeline_sum_sec": pipeline_total,
                    "overhead_sec": round(project_wall - pipeline_total, RESULT_DECIMALS),
                    "n_method_fold_runs": int(runtime_df["n_method_fold_runs"].sum()),
                    "project_wall_sec": project_wall,
                }]),
            ],
            ignore_index=True,
        )
        runtime_df.to_csv(os.path.join(batch_dir, "project_runtime_summary.csv"), index=False)

        method_runtime_rows = []
        if all_fold_timing:
            fold_all = pd.concat(all_fold_timing, ignore_index=True)
            for method in get_run_methods():
                sub = fold_all[fold_all["method"] == method]
                if len(sub) == 0:
                    continue
                method_runtime_rows.append({
                    "run_stamp": run_stamp,
                    "method": method,
                    "method_pipeline_total_sec": round(float(sub["train_pipeline_sec"].sum()), RESULT_DECIMALS),
                    "n_fold_runs": len(sub),
                    "mean_sec_per_fold": round(float(sub["train_pipeline_sec"].mean()), RESULT_DECIMALS),
                })
        method_runtime_df = round_result_df(pd.DataFrame(method_runtime_rows))
        method_runtime_df.to_csv(
            os.path.join(batch_dir, "project_method_runtime.csv"), index=False
        )

        write_project_runtime_report(
            batch_dir, run_stamp, runtime_df, method_runtime_df, len(jobs)
        )
        print(
            f"\n整批项目耗时: {format_duration(project_wall)} "
            f"(pipeline {format_duration(pipeline_total)})"
        )


if __name__ == "__main__":
    main()
