'''
location:
    train_baseline.py
functions:
    train_baseline: Train baseline experiment

文件位置:
    train_baseline.py
函数汇总:
    train_baseline: baseline实验训练代码
'''

import os
import wandb
import warnings
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tqdm import trange
from base_dataloader import load_data, get_dataset
from base_models import EEGNet_model
from base_classes import Classifier
#######################
def train_baseline(epochs=None, dataset_name=None, decompose_method=None, baseline_name=None):
    '''
    baseline实验中的训练代码：
    一、迭代fold及subject
    二、生成保存位置
    三、加载数据
    四、分类器初始化
    五、迭代epochs
    六、train及val
    七、保存权重
    '''
    for subject in range(1, 52 + 1):
        for fold in [1,2,3,4,5]:
            # save file
            output_dir_clf = f'models/{dataset_name}_baseline_{baseline_name}_{epochs}/fold_{fold}/sub_{subject}/'
            os.makedirs(output_dir_clf, exist_ok=True)

            # load data
            print(f'loading data: fold {fold} sub {subject}...')
            X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, X_train_clean, X_val_clean, X_test_clean = load_data(dataset_name, decompose_method, subject, fold)
            train_ds = get_dataset(X_train, X_components_train, y_train, batch_size=32)

            # creat classifier model
            f_classifier = EEGNet_model(nb_classes=2, Chans=64, Samples=480, output_activation='softmax')
            model = Classifier(f_classifier = f_classifier)
            model(X_val)
            model.compile(tf.keras.optimizers.Adam(), tf.keras.losses.CategoricalCrossentropy(from_logits=False))

            best_acc = -1
            for epoch in trange(epochs):
                print(f"fold:{fold}, sub: {subject}, Epoch {epoch+1}/{epochs}")
                # train
                for step, batch_data in enumerate(train_ds):
                    results = model.train_step(batch_data)
                print(f"  train epoch {epoch+1}: loss_cls={results['loss_cls']:.4f}")

                # val
                y_pred, _ = model.f_classifier(X_val, training=False)
                acc = (np.argmax(y_pred, axis=1) == np.argmax(y_val, axis=1)).sum()/len(X_val)
                loss = tf.keras.losses.CategoricalCrossentropy(from_logits=False)(y_val, y_pred)

                # save_weights
                if acc > best_acc:
                    best_acc = acc
                    model.save_weights(output_dir_clf + 'baseline_best_acc.h5')
                print(f"  val epoch {epoch+1}: acc={acc:.4f}, best_acc={best_acc:.4f}")

                if (epoch+1) == 50:
                    model.save_weights(output_dir_clf + 'epoch=50.h5')
                elif (epoch+1) == 100:
                    model.save_weights(output_dir_clf + 'epoch=100.h5')
                elif (epoch+1) == 500:
                    model.save_weights(output_dir_clf + 'epoch=500.h5')
                elif (epoch + 1) == epochs:
                    model.save_weights(output_dir_clf + f'epoch={epochs}.h5')
