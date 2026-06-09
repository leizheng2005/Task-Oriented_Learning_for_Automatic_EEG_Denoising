# code-readme
此文档仅解释此代码的各文件的逻辑结构。

# 1.files
这里四个文件夹都不需要修改，data为EOG及EMG数据，其他的只是保存结果的空文件夹。
## 1.1 cache
用于保存加载moabb后的数据的，保存了每一个fold下每一个sub的train/val/test及原未加噪的数据。

## 1.2 data
eegdenoisenet的原论文的数据，主要用作添加EOG及EMG噪声的。

## 1.3 figures
markdown中需要的png。

## 1.4 models
用于保存实验后的模型权重，格式为.h5

## 1.5 results
用于保存实验后的评价指标，格式为npz

# 2.base
主要实现常用的基础函数类或方法。
## 2.1 base_classes.py
分类器，筛选器的class实现及验证和计算指标函数

## 2.2 base_dataloader.py
这里包括所有的加载数据的代码

## 2.3 base_decompose.py
这里包括分解方法的代码。

## 2.4 base_models.py
模型骨架代码

## 2.5 base_utils.py
计算评价指标（mse，snr等），打印参数。

# 3.main
主函数： 
## 3.1main_baseline.py
用于baseline实验
## 3.2main_framework.py
用于Ours-ICA/PCA/SVD实验。

# 4.train
训练函数代码：
## 4.1 train_baseline.py
用于baseline实验
## 4.2 train_framework.py
用于Ours-ICA/PCA/SVD实验。

# 5.test
测试函数代码：
## 5.1 test_baseline.py
用于baseline实验
## 5.2 test_framework.py
用于Ours-ICA/PCA/SVD实验。

> 雷政 
> 
> leizheng2005@gmail.com
> 
> 202207010219@sust.edu.cn 
> 
> 2026.06.08

