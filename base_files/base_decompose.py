'''
location:
    base_files/base_decompose.py
functions:
    decompose_ica: ICA
    decompose_pca: PCA
    decompose_svd: SVD
remark:
    Run on multiple CPUs to speed up decomposition (ICA,PCA,SVD...)
文件位置：
    base_files/base_decompose.py
函数汇总:
    decompose_ica: ICA实现
    decompose_pca: PCA实现
    decompose_svd: SVD实现
备注：
    分解是在CPU上运行的，可以采用多CPU以加速运行
    e.g. Cho2017数据集一个sub分解预计在15min左右，如果一个cpu的话。如果是16个cpu，可以在10s左右分解完。
'''
def decompose_ica(X):
    trials, channels, samples = X.shape
    components = channels
    X_components = np.zeros((trials, components + 1, channels, samples), dtype=np.float32)
    S = np.zeros((trials, components, samples), dtype=np.float32)
    A = np.zeros((trials, channels, components), dtype=np.float32)
    for t in trange(trials):
        ica = FastICA(n_components=components, random_state=42)
        S[t] = ica.fit_transform(X[t].T).T  # (components, samples)
        A[t] = ica.mixing_  # shape: (channels, components)
        reconstruct_EEG = np.zeros((channels, samples), dtype=np.float32)
        for i in range(components):
            component = np.outer(A[t][:, i], S[t][i, :])  # (channels, samples)
            reconstruct_EEG += component
            X_components[t, i] = component
        X_components[t, -1] = X[t] - reconstruct_EEG
    return X_components

def decompose_pca(X):
    trials, channels, samples = X.shape
    components = channels
    X_components = np.zeros((trials, components+1, channels, samples), dtype=np.float32)
    S = np.zeros((trials, components, samples), dtype=np.float32)
    A = np.zeros((trials, channels, components), dtype=np.float32)
    for t in trange(len(X)):
        pca = PCA(n_components=components, random_state=42)
        S[t] = pca.fit_transform(X[t].T).T  # (n_components, samples)
        A[t] = pca.components_.T  # (channels, n_components)
        reconstruct_EEG = np.zeros((channels, samples), dtype=np.float32)
        for i in range(components):
            V1 = S[t][i][np.newaxis, :]
            V1 = np.repeat(V1, components, axis=0)
            component = A[t][:, i][:,np.newaxis]* V1
            reconstruct_EEG += component
            X_components[t, i] = component
        X_components[t, -1] = X[t] - reconstruct_EEG
    return X_components

def decompose_svd(X):
    trials, channels, samples = X.shape
    components = channels
    X_components = np.zeros((trials, components + 1, channels, samples), dtype=np.float32)
    S = np.zeros((trials, components, samples), dtype=np.float32)
    A = np.zeros((trials, channels, components), dtype=np.float32)
    for t in trange(trials):
        # SVD: X = U @ S_diag @ Vh
        U, S_diag, Vh = np.linalg.svd(X[t], full_matrices=False) # U: (channels, components)，S_diag: (components,)，Vh: (components, samples)
        S[t] = S_diag[:, np.newaxis] * Vh  # (components, samples)
        A[t] = U  # (channels, components)
        reconstruct_EEG = np.zeros((channels, samples), dtype=np.float32)
        for i in range(components):
            component = np.outer(A[t][:, i], S[t][i, :])
            reconstruct_EEG += component
            X_components[t, i] = component
        X_components[t, -1] = X[t] - reconstruct_EEG
    return X_components

import numpy as np
from tqdm import trange
from sklearn.decomposition import PCA
from sklearn.decomposition import FastICA
if __name__ == '__main__':
    '''
    Reference:
        code: base_files/base_dataloader.py
    '''
    epochs = 50  # all epochs
    dataset_name = 'Cho2017-EOG'  # Cho2017/Nakanishi2015/Xiang_data - None/EOG/EMG
    decompose_method = 'ica'  # ica/pca/svd
    baseline_name = 'eegnet'  # eegnex/eegtcnet/deepconvnet
    subject = 1 # 1,2,3,...52
    fold = 1 # 1,2,3,4,5
    print(f'loading data: fold {fold} sub {subject}...')
    X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, X_train_clean, X_val_clean, X_test_clean = load_data(
        dataset_name, decompose_method, subject, fold)

    '''
    Reference:
        code: base_files/base_dataloader.py
    '''
    decompose_method = 'ica' # ica,pca,svd
    print('decomposing data...')
    # decompose data
    if decompose_method == 'pca':
        X_components_train = decompose_pca(X_train)
        X_components_val = decompose_pca(X_val)
        X_components_test = decompose_pca(X_test)
    elif decompose_method == 'svd':
        X_components_train = decompose_svd(X_train)
        X_components_val = decompose_svd(X_val)
        X_components_test = decompose_svd(X_test)
    elif decompose_method == 'ica':
        X_components_train = decompose_ica(X_train)
        X_components_val = decompose_ica(X_val)
        X_components_test = decompose_ica(X_test)
    else:
        raise ValueError('This decomposition method has not been implemented.')


