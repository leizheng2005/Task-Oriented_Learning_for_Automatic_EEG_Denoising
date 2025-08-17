'''
location:
    base_files/base_dataloader.py
functions:
    load_data: load all data
    load_all_eegdenoisenet_data: load EEGdenoiseNet Datasets
    get_std_X: Standardize EEG data
    get_onehot_y: Convert labels to one-hot encoding
    get_dataset: Convert (X, X_components, y) into a TensorFlow Dataset.
    get_noiseEEGdata_multichannel: Add noise with random SNR to multi-channel EEG data.
Reference:
    def load_all_eegdenoisenet_data(EEG_all, noise_all, noise_type):
        code reference: https://github.com/ncclabsustech/EEGdenoiseNet
        paper: https://iopscience.iop.org/article/10.1088/1741-2552/ac2bf8
    def get_noiseEEGdata_multichannel(EEG_data, noise_data):
        code reference: https://github.com/ncclabsustech/EEGdenoiseNet
        paper: https://iopscience.iop.org/article/10.1088/1741-2552/ac2bf8

文件位置:
    base_files/base_dataloader.py
函数汇总:
    load_data: 加载所有数据
    load_all_eegdenoisenet_data: 加载EEGDenoiseNet数据集
    get_std_X: 标准化数据集
    get_onehot_y: 转为onehot编码
    get_dataset: 转为训练集dataset
    get_noiseEEGdata_multichannel: 添加噪声
参考代码及文献出处:
    def load_all_eegdenoisenet_data(EEG_all, noise_all, noise_type):
        code reference: https://github.com/ncclabsustech/EEGdenoiseNet
        paper: https://iopscience.iop.org/article/10.1088/1741-2552/ac2bf8
    def get_noiseEEGdata_multichannel(EEG_data, noise_data):
        code reference: https://github.com/ncclabsustech/EEGdenoiseNet
        paper: https://iopscience.iop.org/article/10.1088/1741-2552/ac2bf8
'''
def load_data(dataset_name, decompose_method, sub, target_fold):
    cache_file = f'cache/{dataset_name}_{decompose_method}/fold_{target_fold}/sub_{sub}.npz'
    if os.path.exists(cache_file):
        data = np.load(cache_file)
        X_train, y_train = data['X_train'], data['y_train']
        X_val, y_val = data['X_val'], data['y_val']
        X_test, y_test = data['X_test'], data['y_test']
        X_components_train = data['X_components_train']
        X_components_val = data['X_components_val']
        X_components_test = data['X_components_test']
        X_train_raw = data['X_train_raw']
        X_val_raw = data['X_val_raw']
        X_test_raw = data['X_test_raw']
    else:
        paradigm = LeftRightImagery(fmin=0.1, fmax=None, resample=160)
        dataset = Cho2017()
        subjects = [sub]

        X, y, metadata = paradigm.get_data(dataset=dataset, subjects=subjects)
        y_onehot = get_onehot_y(y)

        noise_type = 'EOG' # 'EOG' / 'EMG'
        file_location = 'data/'
        if noise_type == 'EOG':
            EEG_all = np.load(file_location + 'EEG_all_epochs.npy')
            noise_all = np.load(file_location + 'EOG_all_epochs.npy')
        elif noise_type == 'EMG':
            EEG_all = np.load(file_location + 'EEG_all_epochs_512hz.npy')
            noise_all = np.load(file_location + 'EMG_all_epochs_512hz.npy')

        _, noise_data = load_all_eegdenoisenet_data(EEG_all=EEG_all, noise_all=noise_all, noise_type=noise_type)

        # 5-fold train:val:test=6:2:2
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        fold = 1
        for train_index, test_index in kf.split(X):
            if fold != target_fold:
                fold += 1
                continue
            else:
                X_train_all, X_test_raw = X[train_index], X[test_index]
                y_train_all, y_test = y_onehot[train_index], y_onehot[test_index]

                X_train_raw, X_val_raw = train_test_split(X_train_all, test_size=0.25, random_state=42)
                y_train, y_val = train_test_split(y_train_all, test_size=0.25, random_state=42)

                # add noise
                X_train = get_noiseEEGdata_multichannel(X_train_raw, noise_data)
                X_val = get_noiseEEGdata_multichannel(X_val_raw, noise_data)
                X_test = get_noiseEEGdata_multichannel(X_test_raw, noise_data)


                X_train, X_val, X_test = get_std_X(X_train, X_val, X_test)
                X_train_raw, X_val_raw, X_test_raw = get_std_X(X_train_raw, X_val_raw, X_test_raw)

                print('X_train', X_train.shape)
                print('X_val', X_val.shape)
                print('X_test', X_test.shape)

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

                os.makedirs(f'cache/{dataset_name}_{decompose_method}/fold_{target_fold}/', exist_ok=True)
                np.savez(cache_file,
                         X_train=X_train, X_val=X_val, X_test=X_test,
                         X_components_train=X_components_train, X_components_val=X_components_val,
                         X_components_test=X_components_test,
                         y_train=y_train, y_val=y_val, y_test=y_test,
                         X_train_raw=X_train_raw, X_val_raw=X_val_raw, X_test_raw=X_test_raw,)
                break
    return X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, X_train_raw, X_val_raw, X_test_raw


def load_all_eegdenoisenet_data(EEG_all, noise_all, noise_type):
    '''
    code reference: https://github.com/ncclabsustech/EEGdenoiseNet
    paper: https://iopscience.iop.org/article/10.1088/1741-2552/ac2bf8
    '''
    if noise_type == 'EMG':  # Training set will Reuse some of the EEG signal to much the number of EMG
        reuse_num = noise_all.shape[0] - EEG_all.shape[0]
        EEG_reuse = EEG_all[0: reuse_num, :]
        EEG_all = np.vstack([EEG_reuse, EEG_all])
        print('EEG segments after reuse: ', EEG_all.shape[0])
    elif noise_type == 'EOG':  # We will drop some of the EEG signal to much the number of EMG
        EEG_all = EEG_all[0:noise_all.shape[0]]
        print('EEG segments after drop: ', EEG_all.shape[0])
    return EEG_all, noise_all

def get_std_X(X_train, X_val, X_test):
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8
    X_train_std = (X_train - mean) / std
    X_val_std = (X_val - mean) / std
    X_test_std = (X_test - mean) / std
    return X_train_std, X_val_std, X_test_std

def get_onehot_y(y):
    Label_template = ['left_hand', 'right_hand']
    y = [str(i) for i in y]
    y_onehot = np.zeros((len(y), len(Label_template)))
    y_onehot[[i for i in range(len(y))], [Label_template.index(i) for i in y]] = 1
    return y_onehot

def get_dataset(X, X_components, y, batch_size=32, shuffle=True, buffer_size=1024):
    dataset = tf.data.Dataset.from_tensor_slices(((X, X_components), y))
    if shuffle:
        dataset = dataset.shuffle(buffer_size)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset

def get_noiseEEGdata_multichannel(EEG_data, noise_data):
    '''
    code reference: https://github.com/ncclabsustech/EEGdenoiseNet
    paper: https://iopscience.iop.org/article/10.1088/1741-2552/ac2bf8
    '''
    num_trials, num_channels, num_points = EEG_data.shape
    noiseEEG_list = []
    noise_data = noise_data[np.random.permutation(noise_data.shape[0])]
    def random_crop_noise(noise, target_length):
        if len(noise) <= target_length:
            return np.tile(noise, (target_length // len(noise)+1))[:target_length]
        else:
            start_idx = np.random.randint(0, len(noise) -target_length +1)
            return noise[start_idx:start_idx+target_length]
    for i in range(num_trials):
        eeg = EEG_data[i]
        noise_ch = noise_data[i]
        SNR_train_dB = np.random.uniform(-5, 5, num_channels)
        SNR_train = 10 ** (0.05 * SNR_train_dB)
        eeg_noisy = []
        for ch in range(num_channels):
            eeg_ch = eeg[ch]
            noise_ch = random_crop_noise(noise_ch, eeg_ch.shape[-1])
            coe = get_rms(eeg_ch) / (get_rms(noise_ch) * SNR_train[ch])
            noise_ch = noise_ch * coe
            eeg_ch_noisy = eeg_ch + noise_ch
            eeg_noisy.append(eeg_ch_noisy)
        eeg_noisy = np.stack(eeg_noisy, axis=0)  # (64, T)
        noiseEEG_list.append(eeg_noisy)
    noiseEEG = np.stack(noiseEEG_list, axis=0)  # (N, 64, T)
    return noiseEEG

import os
import numpy as np
import tensorflow as tf
from moabb.datasets import Cho2017
from moabb.paradigms import LeftRightImagery
from .base_utils import get_rms
from .base_decompose import decompose_ica, decompose_pca, decompose_svd
from sklearn.model_selection import train_test_split, KFold
if __name__ == '__main__':
    '''
    Reference:
        code: train_files/train_baseline.py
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






