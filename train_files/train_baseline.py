import os
import numpy as np
import tensorflow as tf
from tqdm import trange
from base_files.base_dataloader import load_data, get_dataset
from base_files.base_models import EEGNet_model
from base_files.base_classes import Classifier
#######################
def train_baseline(epochs=None, dataset_name=None, decompose_method=None, baseline_name=None):
    for fold in [1,2,3,4,5]:
        for subject in range(1,52+1):
            # save file
            output_dir_clf = f'models/{dataset_name}_baseline_{baseline_name}_{epochs}/fold_{fold}/sub_{subject}/'
            os.makedirs(output_dir_clf, exist_ok=True)

            # load data
            print(f'loading data: fold {fold} sub {subject}...')
            X_train, X_val, X_test, X_components_train, X_components_val, X_components_test, y_train, y_val, y_test, X_train_clean, X_val_clean, X_test_clean  = load_data(dataset_name, decompose_method, subject, fold)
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

                # update classifier model
                if acc > best_acc:
                    best_acc = acc
                    model.save_weights(output_dir_clf + 'baseline_best_acc.h5')
                print(f"  val epoch {epoch+1}: acc={acc:.4f}, best_acc={best_acc:.4f}")

                if (epoch+1) == 20:
                    model.save_weights(output_dir_clf + 'epoch=20.h5')
                elif (epoch+1) == epochs:
                    model.save_weights(output_dir_clf + f'epoch={epochs}.h5')
