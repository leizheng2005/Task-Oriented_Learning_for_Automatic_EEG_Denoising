import numpy as np
from base_files.base_dataloader import load_data
from base_files.base_models import EEGNet_model
from base_files.base_classes import Classifier, evaluate_classification_metrics
from base_files.base_utils import get_mse, get_snr
from base_files.base_utils import print_results
def test_baseline(epochs=None, dataset_name=None, decompose_method=None, baseline_name=None):

    ACC = [[],[],[],[],[]]
    PRECISION = [[],[],[],[],[]]
    RECALL = [[],[],[],[],[]]
    F1 = [[],[],[],[],[]]
    MSE = [[], [], [], [], []]
    SNR = [[], [], [], [], []]

    for fold in [1,2,3,4,5]:
        for subject in range(1,52+1):
            output_dir_clf = f'models/{dataset_name}_baseline_{baseline_name}_{epochs}/fold_{fold}/sub_{subject}/'
            print(f'loading fold {fold} subject {subject}')
            X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, X_train_clean, X_val_clean, X_test_clean = load_data(
                dataset_name, decompose_method, subject, fold)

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

    print('==Results-baseline=========')
    print(f'datasets: ', dataset_name)
    print(f'{dataset_name}_baseline_{baseline_name}_{epochs}')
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

