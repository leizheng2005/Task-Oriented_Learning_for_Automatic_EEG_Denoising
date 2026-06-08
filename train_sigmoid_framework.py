'''
location:
    train_sigmoid_framework.py
functions:
    train_sigmoid_framework: Train Ours experiment

文件位置:
    train_sigmoid_framework.py
函数汇总:
    train_sigmoid_framework: Ours实验训练代码
'''
import moabb
import warnings
import wandb
import os
import tensorflow as tf
from tqdm import trange
from tensorflow import keras
import gc
from base_dataloader import load_data, get_dataset
from base_models import EEGNet_model, sigmoid_selector
from base_classes import Classifier, Component_selection_sigmoid, eval_model_sigmoid, DecaySchedule

def train_sigmoid_framework(baseline_epochs=None, epochs = None, dataset_name=None,decompose_method=None, baseline_name=None):
    '''
    ours实验中的训练代码：
    一、迭代fold及subject
    二、生成保存位置
    三、加载数据
    四、分类器及筛选器初始化及warmup调节
    五、迭代epochs
    六、train及val
    七、保存权重及清理显存
    '''
    for subject in range(1, 52 + 1):
        for fold in [1,2,3,4,5]:
            # output file
            output_dir = f'models/{dataset_name}_{decompose_method}_sigmoid_{baseline_name}/fold_{fold}/sub_{subject}/'
            output_dir_clf = f'models/{dataset_name}_baseline_{baseline_name}_{baseline_epochs}/fold_{fold}/sub_{subject}/'
            os.makedirs(output_dir, exist_ok=True)
            # load data
            X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, X_train_clean, X_val_clean, X_test_clean = load_data(dataset_name, decompose_method, subject, fold)
            train_ds = get_dataset(X_train, X_components_train, y_train, batch_size=32)
            # selection and classifier

            f_selection = sigmoid_selector(feat_dim=240)
            f_classifier = EEGNet_model(nb_classes=2, Chans=64, Samples=480, output_activation='softmax')

            # load weights
            Model = Classifier(f_classifier = f_classifier)
            Model(X_val)
            Model.load_weights(output_dir_clf + 'baseline_best_acc.h5')
            # creat model and compile
            model = Component_selection_sigmoid(f_selection, Model.f_classifier)

            total_steps = int(epochs * 2)  # epochs = 50 steps = 100*0.6/32=1.875 -> 2
            base_lr = 1e-3

            lr_schedule_selector = DecaySchedule(base_lr,total_steps)
            optimizer_selector = tf.keras.optimizers.AdamW(learning_rate=lr_schedule_selector,amsgrad=True,)

            lr_schedule_classifier = DecaySchedule(base_lr, total_steps)
            optimizer_classifier = tf.keras.optimizers.AdamW(learning_rate=lr_schedule_classifier,amsgrad=True,)

            model.compile(
            optimizer_selector=optimizer_selector,
            optimizer_classifier=optimizer_classifier,
            loss_fn=tf.keras.losses.CategoricalCrossentropy(from_logits=False),
            )

            # save best model
            best_acc = -1
            best_recons_acc = -1
            for epoch in trange(epochs):
                print(f"fold:{fold}, sub: {subject}, Epoch {epoch+1}/{epochs}")
                # train
                for step, batch_data in enumerate(train_ds):
                    results = model.train_step(batch_data)
                print(f"  train epoch {epoch+1}: loss_sel={results['loss_sel']:.4f}, loss_cls={results['loss_cls']:.4f}")

                # val
                results = eval_model_sigmoid(model, X_val, X_components_val, y_val)
                acc_recons = results['acc_recons']
                acc_orig = results['acc_orig']
                if acc_orig > best_acc:
                    best_acc = acc_orig
                    model.save_weights(output_dir + 'val_best_acc.h5')
                if acc_recons > best_recons_acc:
                    best_recons_acc = acc_recons
                    model.save_weights(output_dir + 'val_best_acc_recons.h5')
                print(f"  val epoch {epoch+1}: acc_recons={acc_recons:.4f}, acc_orig={acc_orig:.4f}")

                if (epoch+1) == 50:
                    model.save_weights(output_dir + 'epoch=10.h5')
                elif (epoch+1) == 100:
                    model.save_weights(output_dir + 'epoch=100.h5')
                elif (epoch+1) == 500:
                    model.save_weights(output_dir + 'epoch=500.h5')
                elif (epoch + 1) == epochs:
                    model.save_weights(output_dir + f'epoch={epochs}.h5')
            # 清理显存，必须要要写，不能注释掉，不然会cuda溢出
            del X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, train_ds, acc_recons, acc_orig, results
            gc.collect()
            tf.keras.backend.clear_session()



