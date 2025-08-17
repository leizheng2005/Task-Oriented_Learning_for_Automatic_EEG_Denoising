import os
from train_files.train_baseline import train_baseline
from test_files.test_baseline import test_baseline
if __name__ == '__main__':
   os.environ['CUDA_VISIBLE_DEVICES']='0'
   epochs = 50 # all pre-trained epochs: 50 for Cho2017/Xiang_Data 500 for Nakanishi2015
   dataset_name = 'Cho2017-EOG'  # Cho2017/Nakanishi2015/Xiang_Data - None/EOG/EMG
   decompose_method = 'ica'  # ica/pca/svd
   baseline_name = 'eegnet'  # eegnet/eegnex/eegtcnet/deepconvnet

   # train/test baseline
   train_baseline(epochs=epochs, dataset_name=dataset_name, decompose_method=decompose_method, baseline_name=baseline_name)
   test_baseline(epochs=epochs, dataset_name=dataset_name, decompose_method=decompose_method, baseline_name=baseline_name)