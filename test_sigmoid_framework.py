'''
location:
    test_sigmoid_framework.py
functions:
    test_sigmoid_framework: Test Ours experiment

文件位置:
    test_sigmoid_framework.py
函数汇总:
    test_sigmoid_framework: Ours实验测试代码
'''
import os
import warnings
import numpy as np
import tensorflow as tf
from base_dataloader import load_data
from base_models import EEGNet_model, sigmoid_selector
from base_classes import Component_selection_sigmoid, eval_model_sigmoid
from base_utils import print_results

def test_sigmoid_framework(baseline_epochs=None, epochs=None, dataset_name=None,decompose_method=None, baseline_name=None, SNR_dB=None):
    '''
    ours实验中的测试代码：
    一、初始化结果列表及迭代fold及subject
    二、生成保存位置
    三、加载数据
    四、加载分类器及筛选器权重
    五、test数据
    六、保存结果到npz中
    七、打印可视化一下
    '''
    ACC = [[],[],[],[],[]]
    PRECISION = [[],[],[],[],[]]
    RECALL = [[],[],[],[],[]]
    F1 = [[],[],[],[],[]]
    MSE = [[], [], [], [], []]
    SNR = [[], [], [], [], []]
    retain_prob = [[],[],[],[],[]]

    for subject in range(1, 52 + 1):
        for fold in [1,2,3,4,5]:
            output_dir = f'models/{dataset_name}_{decompose_method}_sigmoid_{baseline_name}_AdamW_True_cosine_grad/fold_{fold}/sub_{subject}/'
            print(f'loading fold {fold} subject {subject}')
            # selection and classifier
            f_selection = sigmoid_selector(feat_dim=240)
            f_classifier = EEGNet_model(nb_classes=2, Chans=64, Samples=480, output_activation='softmax')
            # data, model and load baseline
            X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, X_train_clean, X_val_clean, X_test_clean = load_data(dataset_name, decompose_method, subject, fold)
            model = Component_selection_sigmoid(f_selection, f_classifier)
            model((X_test, X_components_test))

            model.load_weights(output_dir + f'epoch={epochs}.h5')
            results = eval_model_sigmoid(model, X_test, X_components_test, y_test, X_test_clean)
            ACC[fold-1].append(results['acc_recons'])
            PRECISION[fold - 1].append(results['precision'])
            RECALL[fold - 1].append(results['recall'])
            F1[fold - 1].append(results['f1'])
            MSE[fold - 1].append(results['mse'])
            SNR[fold - 1].append(results['snr'])
            retain_prob[fold-1].append(results['retain_prob'])
        cache = f'results/{dataset_name}-{decompose_method}/Ours_{decompose_method.upper()}/sub_{subject}.npz'
        os.makedirs(f'results/{dataset_name}-{decompose_method}/Ours_{decompose_method.upper()}', exist_ok=True)
        np.savez(cache,
                 fold_1_ACC=ACC[0][subject-1], fold_2_ACC=ACC[1][subject-1], fold_3_ACC=ACC[2][subject-1], fold_4_ACC=ACC[3][subject-1],fold_5_ACC=ACC[4][subject-1],
                 fold_1_PRECISION=PRECISION[0][subject - 1], fold_2_PRECISION=PRECISION[1][subject - 1],
                 fold_3_PRECISION=PRECISION[2][subject - 1], fold_4_PRECISION=PRECISION[3][subject - 1],
                 fold_5_PRECISION=PRECISION[4][subject - 1],
                 fold_1_RECALL=RECALL[0][subject - 1], fold_2_RECALL=RECALL[1][subject - 1],
                 fold_3_RECALL=RECALL[2][subject - 1], fold_4_RECALL=RECALL[3][subject - 1],
                 fold_5_RECALL=RECALL[4][subject - 1],
                 fold_1_F1=F1[0][subject - 1], fold_2_F1=F1[1][subject - 1], fold_3_F1=F1[2][subject - 1],
                 fold_4_F1=F1[3][subject - 1], fold_5_F1=F1[4][subject - 1],
                 fold_1_MSE=MSE[0][subject-1],fold_2_MSE=MSE[1][subject-1], fold_3_MSE=MSE[2][subject-1], fold_4_MSE=MSE[3][subject-1],fold_5_MSE=MSE[4][subject-1],
                 fold_1_SNR=SNR[0][subject-1],fold_2_SNR=SNR[1][subject-1], fold_3_SNR=SNR[2][subject-1], fold_4_SNR=SNR[3][subject-1],fold_5_SNR=SNR[4][subject-1])

    print('==Results-framework=========')
    print(f'datasets: ', dataset_name)
    print(f'{dataset_name}_{decompose_method}_sigmoid_{baseline_name}_{baseline_epochs}+{epochs} SNR {SNR_dB}')
    print("metrics: ACC")
    print_results(ACC, multiple_100=True)
    print("metrics: Precision")
    print_results(PRECISION, multiple_100=True)
    print("metrics: Recall")
    print_results(RECALL, multiple_100=True)
    print("metrics: F1")
    print_results(F1, multiple_100=True)
    print("metrics: MSE")
    print_results(MSE, multiple_100=False)
    print("metrics: SNR")
    print_results(SNR, multiple_100=False)
    print("metrics: retrain_prob")
    print_results(retain_prob, multiple_100=False)




