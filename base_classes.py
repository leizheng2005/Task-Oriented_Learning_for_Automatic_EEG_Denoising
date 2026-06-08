'''
location:
    base_classes.py
classes:
    Classifier: The Task-Proxy Model
    Component_selection_sigmoid: The Framework (Ours)
    DecaySchedule: Cosine Decay
functions:
    eval_model_sigmoid: To Test The Framework
    evaluate_classification_metrics: Get ACC, Precision, Recall, F1 score.

文件位置:
    base_classes.py
类汇总:
    Classifier: 分类器模型
    Component_selection_sigmoid: 框架实现
    DecaySchedule: Cosine Decay
函数汇总:
    eval_model_sigmoid: 测试代码
    evaluate_classification_metrics: 评估分类指标代码
'''
import tensorflow as tf
from tensorflow import keras
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from base_utils import get_mse, get_cc,get_snr,get_rrmse_spectral,get_rrmse_temporal, get_rmse, get_rrmse
'''
Classifier 分类器用这个类
'''
class Classifier(keras.Model):
    def __init__(self, f_classifier, **kwargs):
        super().__init__(**kwargs)
        self.f_classifier = f_classifier

    def compile(self, optimizer_classifier, loss_fn,  **kwargs):
        super().compile(**kwargs)
        self.optimizer_classifier = optimizer_classifier
        self.loss_fn = loss_fn

    @tf.function
    def train_step(self, data):
        (X,_), y = data
        with tf.GradientTape() as tape:
            y_pred, _ = self.f_classifier(X, training=True)
            loss_cls = self.loss_fn(y, y_pred)

        # optimizer
        grads_cls = tape.gradient(loss_cls, self.f_classifier.trainable_variables)
        self.optimizer_classifier.apply_gradients(zip(grads_cls, self.f_classifier.trainable_variables))

        results = {"loss_cls": loss_cls}
        return results

    def call(self, X):
        return self.f_classifier(X, training=False)


'''
Component_selection_sigmoid 成分筛选器 用这个类
'''
class Component_selection_sigmoid(tf.keras.Model):
    def __init__(self, f_selector, f_classifier):
        super().__init__()
        self.f_selector = f_selector
        self.f_classifier = f_classifier

    def compile(self, optimizer_selector, optimizer_classifier, loss_fn):
        super().compile()
        self.optimizer_selector = optimizer_selector
        self.optimizer_classifier = optimizer_classifier
        self.loss_fn = loss_fn

    @tf.function
    def train_step(self, data):
        (X, X_components), y = data
        X = tf.cast(X, tf.float32)
        batch_size = tf.shape(X)[0]
        n_components = tf.shape(X_components)[1]

        # Step 1: selector
        with tf.GradientTape() as tape_sel:
            comps_flat = tf.reshape(X_components, [batch_size * n_components, tf.shape(X_components)[2], tf.shape(X_components)[3]]) # (B*C, ch, time)

            ##################################
            _, feat_comp = self.f_classifier(comps_flat, training=False)  # (B*C, F)
            retain_prob = self.f_selector(feat_comp, training=True)  # (B*C, 1)
            weights = tf.reshape(retain_prob, [batch_size, n_components, 1, 1])  # (B, C, 1, 1)
            ##################################

            # reconstruct data
            X_weighted = X_components * weights
            X_recons = tf.reduce_sum(X_weighted, axis=1)  # (B, ch, time)

            # classify
            y_recons, _ = self.f_classifier(X_recons, training=False)
            loss_sel = self.loss_fn(y, y_recons)
        # opt selector
        grads_sel = tape_sel.gradient(loss_sel, self.f_selector.trainable_variables)
        grads_sel, _ = tf.clip_by_global_norm(grads_sel, clip_norm=1.0)
        self.optimizer_selector.apply_gradients(zip(grads_sel, self.f_selector.trainable_variables))
        # Step 2: classifier
        with tf.GradientTape() as tape_cls:
            y_recons, _ = self.f_classifier(X_recons, training=True)
            loss_cls = self.loss_fn(y, y_recons)

        grads_cls = tape_cls.gradient(loss_cls, self.f_classifier.trainable_variables)
        grads_cls, _ = tf.clip_by_global_norm(grads_cls, clip_norm=1.0)
        self.optimizer_classifier.apply_gradients(zip(grads_cls, self.f_classifier.trainable_variables))

        results = {"loss_sel": loss_sel, "loss_cls": loss_cls, 'retain_prob': tf.reduce_mean(retain_prob), 'mse': tf.reduce_mean(tf.square(X_recons-X))}
        return results



    def call(self, inputs, training=False):
        X_EEG, _ = inputs
        return self.f_classifier(X_EEG, training=training)

class DecaySchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, base_lr, total_steps):
        super().__init__()
        self.base_lr = base_lr
        self.cosine_schedule = tf.keras.optimizers.schedules.CosineDecay(
            initial_learning_rate=base_lr,
            decay_steps=total_steps,
            alpha=0.9)
    def __call__(self, step):
        return self.cosine_schedule(step)


'''
二、验证及计算指标
evaluate_classification_metrics 得到分类指标
eval_model_sigmoid 验证模型返回指标
'''

def evaluate_classification_metrics(y_true, y_pred_probs):
    if y_true.ndim > 1 and y_true.shape[1] > 1:
        y_true = np.argmax(y_true, axis=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    acc = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='macro')
    recall = recall_score(y_true, y_pred, average='macro')
    f1 = f1_score(y_true, y_pred, average='macro')

    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }

def eval_model_sigmoid(model, X, X_components, y, X_clean):
    # 1.basic info
    X = tf.cast(X, tf.float32)
    batch_size = tf.shape(X)[0]
    n_components = tf.shape(X_components)[1]
    comps_flat = tf.reshape(X_components,[X_components.shape[0] * X_components.shape[1],X_components.shape[2],X_components.shape[3]])

    _, feat_comp = model.f_classifier(comps_flat, training=False)  # (B*C, F)
    retain_prob = model.f_selector(feat_comp, training=False)  # (B*C, 1)
    weights = tf.reshape(retain_prob, [batch_size, n_components, 1, 1])  # (B, C, 1, 1)

    # 2.reconstruct
    X_weighted = X_components * weights
    X_recons = tf.reduce_sum(X_weighted, axis=1)  # (B, chan, samples)

    # 3.get metrics (ACC, Precision, Recall, F1 score, MSE, SNR...)
    y_recons, _ = model.f_classifier(X_recons, training=False)
    acc_recons = ((np.argmax(np.array(y_recons), axis=1) == np.argmax(np.array(y), axis=1)).sum()) / X_recons.shape[0]
    loss_recons = tf.keras.losses.CategoricalCrossentropy(from_logits=False)(y, y_recons)

    metrics_list = evaluate_classification_metrics(y_true=y, y_pred_probs=y_recons)
    precision = metrics_list['precision']
    recall = metrics_list['recall']
    f1 = metrics_list['f1']

    mse = get_mse(clean=X_clean, denoise=X_recons)
    snr = get_snr(clean=X_clean, denoise=X_recons)

    results = {'acc_recons': acc_recons, 'loss_recons': loss_recons,
               'retain_prob': tf.reduce_mean(retain_prob),
               'precision': precision, 'recall':recall, 'f1':f1,
               'mse': mse, 'snr': snr, 'X_recons':X_recons}
    return results



