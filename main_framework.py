import os
from train_sigmoid_framework import train_sigmoid_framework
from test_sigmoid_framework import test_sigmoid_framework

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    epochs = 50 # framework's epochs
    baseline_epochs = 50 # Pre-trained epochs
    dataset_name = 'Cho2017-EOG' # Cho2017/Nakanishi2015/Xiang_Data - None/EOG/EMG
    baseline_name = 'eegnet' # eegnet/eegnex/eegtcnet/deepconvnet
    for decompose_method in ['ica']:  # decompose_methods: ['ica','pca', 'svd']
        train_sigmoid_framework(baseline_epochs=baseline_epochs, epochs=epochs, dataset_name=dataset_name, decompose_method=decompose_method, baseline_name=baseline_name)
        test_sigmoid_framework(baseline_epochs=baseline_epochs, epochs=epochs, dataset_name=dataset_name, decompose_method=decompose_method, baseline_name=baseline_name)


