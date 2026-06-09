'''
location:
    base_decompose.py
functions:
    decompose_ica: ICA
    decompose_pca: PCA
    decompose_svd: SVD
remark:
    Run on multiple CPUs to speed up decomposition (ICA,PCA,SVD...)

文件位置：
    base_decompose.py
函数汇总:
    decompose_ica: ICA实现
    decompose_pca: PCA实现
    decompose_svd: SVD实现
备注：
    分解是在CPU上运行的，故可以采用多CPU以加速运行
    e.g. Cho2017数据集一个sub分解预计在15min左右，如果一个cpu的话。如果是16个cpu，可以在10s左右分解完。
'''

'''
这里是多CPU加速分解方法，ica，pca，svd。
'''
from joblib import Parallel, delayed
import numpy as np
from tqdm import trange
import os
import warnings
warnings.filterwarnings("ignore")
def process_trial_svd(X_t, components):
    """
    并行处理单个 trial 的 SVD 分解
    输入:
        X_t: (channels, samples)
        components: 通道数
    输出:
        X_component_t: (components+1, channels, samples)
    """
    U, S_diag, Vh = np.linalg.svd(X_t, full_matrices=False)  # U:(channels,components), S_diag:(components,), Vh:(components,samples)

    S_t = S_diag[:, np.newaxis] * Vh  # (components, samples)
    A_t = U  # (channels, components)

    channels, samples = X_t.shape
    reconstruct_EEG = np.zeros((channels, samples), dtype=np.float32)
    X_component_t = np.zeros((components + 1, channels, samples), dtype=np.float32)

    for i in range(components):
        component = np.outer(A_t[:, i], S_t[i, :])
        reconstruct_EEG += component
        X_component_t[i] = component

    X_component_t[-1] = X_t - reconstruct_EEG
    return X_component_t


def decompose_svd(X, n_jobs=16):
    """
    并行版 SVD 分解
    输入:
        X: np.ndarray, shape (trials, channels, samples)
        n_jobs: 并行核数（默认 CPU 核数-2）
    输出:
        X_components: np.ndarray, shape (trials, components+1, channels, samples)
    """
    trials, channels, samples = X.shape
    components = channels

    if n_jobs is None:
        n_jobs = max(1, os.cpu_count() - 2)

    print(f"使用 {n_jobs} 个 CPU 核心进行 SVD 并行分解...")

    results = Parallel(n_jobs=n_jobs)(
        delayed(process_trial_svd)(X[t], components) for t in trange(trials)
    )

    X_components = np.stack(results, axis=0).astype(np.float32)
    return X_components



from joblib import Parallel, delayed
from sklearn.decomposition import PCA
import numpy as np
from tqdm import trange
def process_trial_return_only_components(X_t, components):
    """
    并行处理单个 trial，仅返回 X_component_t
    """
    pca = PCA(n_components=components, random_state=42)
    S_t = pca.fit_transform(X_t.T).T  # (components, samples)
    A_t = pca.components_.T           # (channels, components)

    channels, samples = X_t.shape
    reconstruct_EEG = np.zeros((channels, samples), dtype=np.float32)
    X_component_t = np.zeros((components+1, channels, samples), dtype=np.float32)

    for i in range(components):
        V1 = np.repeat(S_t[i][np.newaxis, :], components, axis=0)
        component = A_t[:, i][:, np.newaxis] * V1
        reconstruct_EEG += component
        X_component_t[i] = component

    X_component_t[-1] = X_t - reconstruct_EEG
    return X_component_t

def decompose_pca(X, n_jobs=16):
    """
    并行版本的 decompose_pca，仅返回 X_components
    输入:
        X: np.ndarray, shape (trials, channels, samples)
    输出:
        X_components: (trials, components+1, channels, samples)
    """
    trials, channels, samples = X.shape
    components = channels

    if n_jobs is None:
        n_jobs = max(1, os.cpu_count() - 2)

    print(f"使用 {n_jobs} 个 CPU 核心进行并行 PCA 处理...")

    results = Parallel(n_jobs=n_jobs)(
        delayed(process_trial_return_only_components)(X[t], components) for t in trange(trials)
    )

    X_components = np.stack(results, axis=0).astype(np.float32)
    return X_components


from sklearn.decomposition import FastICA
from joblib import Parallel, delayed
import numpy as np
from tqdm import trange
import os

def process_trial_ica(X_t, components):
    """
    并行处理一个 trial 的 ICA，返回 (components+1, channels, samples)
    """
    ica = FastICA(n_components=components, random_state=42)
    S_t = ica.fit_transform(X_t.T).T  # (components, samples)
    A_t = ica.mixing_  # (channels, components)

    channels, samples = X_t.shape
    reconstruct_EEG = np.zeros((channels, samples), dtype=np.float32)
    X_component_t = np.zeros((components + 1, channels, samples), dtype=np.float32)

    for i in range(components):
        component = np.outer(A_t[:, i], S_t[i, :])  # (channels, samples)
        reconstruct_EEG += component
        X_component_t[i] = component

    X_component_t[-1] = X_t - reconstruct_EEG
    return X_component_t

def decompose_ica(X, n_jobs=16):
    """
    并行版 ICA 分解函数，仅返回 X_components
    输入:
        X: np.ndarray, shape (trials, channels, samples)
    输出:
        X_components: np.ndarray, shape (trials, components+1, channels, samples)
    """
    trials, channels, samples = X.shape
    components = channels

    if n_jobs is None:
        n_jobs = max(1, os.cpu_count() - 2)

    print(f"使用 {n_jobs} 个 CPU 核心进行 FastICA 并行分解...")

    results = Parallel(n_jobs=n_jobs)(
        delayed(process_trial_ica)(X[t], components) for t in trange(trials)
    )

    X_components = np.stack(results, axis=0).astype(np.float32)
    return X_components