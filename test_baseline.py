'''
location:
    test_baseline.py
functions:
    test_baseline: Test baseline experiment

文件位置:
    test_baseline.py
函数汇总:
    test_baseline: baseline实验测试代码
'''

import os
import warnings
import numpy as np
from base_dataloader import load_data
from base_models import EEGNet_model
from base_classes import Classifier, evaluate_classification_metrics
from base_utils import print_results, get_mse, get_cc, get_snr, get_rrmse_spectral, get_rrmse_temporal, get_psd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

def test_baseline(epochs=None, dataset_name=None, decompose_method=None, baseline_name=None, SNR_dB=None):
    '''
    baseline实验中的测试代码：
    一、初始化结果列表及迭代fold及subject
    二、生成保存位置
    三、加载数据
    四、加载分类器权重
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
    for subject in range(1, 52 + 1):
        for fold in [1,2,3,4,5]:
            output_dir_clf = f'models/{dataset_name}_baseline_{baseline_name}_{epochs}/fold_{fold}/sub_{subject}/'
            X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, X_train_clean, X_val_clean, X_test_clean = load_data(dataset_name, decompose_method, subject, fold)

            print(f'loading fold {fold} subject {subject}')
            # classifier model
            f_classifier = EEGNet_model(nb_classes=2, Chans=64, Samples=480, output_activation='softmax')

            # load baseline
            Model = Classifier(f_classifier = f_classifier)
            Model(X_val)
            Model.load_weights(output_dir_clf + 'baseline_best_acc.h5')

            # test
            y_pred, _ = Model.f_classifier(X_test, training=False)
            acc = (np.argmax(y_pred, axis=1) == np.argmax(y_test, axis=1)).sum()/len(X_test)
            metrics_list = evaluate_classification_metrics(y_true=y_test, y_pred_probs=y_pred)
            precision = metrics_list['precision']
            recall = metrics_list['recall']
            f1 = metrics_list['f1']
            mse = get_mse(clean=X_test_clean, denoise=X_test)
            snr = get_snr(clean=X_test_clean, denoise=X_test)

            ACC[fold - 1].append(acc)
            PRECISION[fold - 1].append(precision)
            RECALL[fold - 1].append(recall)
            F1[fold - 1].append(f1)
            MSE[fold - 1].append(mse)
            SNR[fold - 1].append(snr)
        cache = f'results/{dataset_name}-{decompose_method}/Baseline/fold_{fold}/sub_{subject}.npz'
        os.makedirs(f'results/{dataset_name}/-{decompose_method}/Baseline', exist_ok=True)
        np.savez(cache,fold_1_ACC=ACC[0][subject-1], fold_2_ACC=ACC[1][subject-1], fold_3_ACC=ACC[2][subject-1], fold_4_ACC=ACC[3][subject-1],fold_5_ACC=ACC[4][subject-1],
                 fold_1_MSE=MSE[0][subject-1],fold_2_MSE=MSE[1][subject-1], fold_3_MSE=MSE[2][subject-1], fold_4_MSE=MSE[3][subject-1],fold_5_MSE=MSE[4][subject-1],
                 fold_1_SNR=SNR[0][subject-1],fold_2_SNR=SNR[1][subject-1], fold_3_SNR=SNR[2][subject-1], fold_4_SNR=SNR[3][subject-1],fold_5_SNR=SNR[4][subject-1],)


    print('==Results-baseline=========')
    print(f'datasets: ', dataset_name)
    print(f'{dataset_name}_baseline_{baseline_name}_decomposed_method_{decompose_method}_epochs_{epochs}')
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

