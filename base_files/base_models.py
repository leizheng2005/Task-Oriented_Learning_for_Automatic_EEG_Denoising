'''
location:
    base_files/base_models.py
functions:
    EEGNet_model: EEGNet
    sigmoid_selector: The Simple Selector
Reference:
    def EEGNet_model:
        code reference: https://github.com/vlawhern/arl-eegmodels
        paper: https://iopscience.iop.org/article/10.1088/1741-2552/aace8c
        arxiv: https://arxiv.org/abs/1611.08024

文件位置:
    base_files/base_models.py
函数汇总:
    EEGNet_model: EEGNet实现
    sigmoid_selector: 简单的筛选器实现
Reference:
    def EEGNet_model:
        code reference: https://github.com/vlawhern/arl-eegmodels
        paper: https://iopscience.iop.org/article/10.1088/1741-2552/aace8c
        arxiv: https://arxiv.org/abs/1611.08024
'''
def EEGNet_model(nb_classes=None,Chans=None,Samples=None, output_activation='None',
                 dropoutRate=0.5,
                 kernLength=64,
                 F1=8,
                 D=2,
                 F2=16,
                 norm_rate=0.25,
                 dropoutType='Dropout',
                 ):
    '''
    code reference: https://github.com/vlawhern/arl-eegmodels
    paper: https://iopscience.iop.org/article/10.1088/1741-2552/aace8c
    arxiv: https://arxiv.org/abs/1611.08024
    '''
    if dropoutType == 'SpatialDropout2D':
        Drop = SpatialDropout2D
    elif dropoutType == 'Dropout':
        Drop = Dropout
    else:
        raise ValueError("dropoutType must be one of 'SpatialDropout2D' or 'Dropout'.")

    # input: (Chans, Samples)
    input1 = Input(shape=(Chans, Samples), name='EEG_input')
    # add dim -> (Chans, Samples, 1)
    x = Lambda(lambda x: tf.expand_dims(x, -1), name='add_channel_dim')(input1)

    # Block 1: Temporal + Spatial Conv
    x = Conv2D(F1, (1, kernLength), padding='same', use_bias=False, name='Conv2D_1')(x)
    x = BatchNormalization(name='BN_1')(x)
    x = DepthwiseConv2D((Chans, 1), depth_multiplier=D, use_bias=False,
                        depthwise_constraint=max_norm(1.), name='DepthwiseConv2D')(x)
    x = BatchNormalization(name='BN_2')(x)
    x = Activation('elu', name='Act_elu_1')(x)
    x = AveragePooling2D((1, 4), name='AvgPool_1')(x)
    x = Drop(dropoutRate, name='Dropout_1')(x)

    # Block 2: Separable Conv
    x = SeparableConv2D(F2, (1, 16), padding='same', use_bias=False, name='SeparableConv2D')(x)
    x = BatchNormalization(name='BN_3')(x)
    x = Activation('elu', name='Act_elu_2')(x)
    x = AveragePooling2D((1, 8), name='AvgPool_2')(x)
    x = Drop(dropoutRate, name='Dropout_2')(x)

    # Classifier / Selection head
    x_flatten = Flatten(name='flatten')(x)
    x = Dense(nb_classes, kernel_constraint=max_norm(norm_rate), name='dense')(x_flatten)
    if output_activation:
        x = Activation(output_activation, name=output_activation)(x)
    return keras.Model(inputs=input1, outputs=[x, x_flatten], name=f'EEGNet_{output_activation}')

def sigmoid_selector(feat_dim=None, norm_rate=0.25):
    x_flatten = Input(shape=(feat_dim,))
    x = Dense(1, kernel_constraint=max_norm(norm_rate), name='dense')(x_flatten)
    output = Activation('sigmoid')(x)
    return tf.keras.Model(inputs=x_flatten, outputs=output, name='SigmoidSelector')

import os
import tensorflow as tf
from tensorflow import keras
from keras.layers import Input, Conv2D, DepthwiseConv2D, SeparableConv2D, BatchNormalization, Activation, AveragePooling2D, Dropout, SpatialDropout2D, Flatten, Dense, Lambda
from keras.constraints import max_norm
if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    print('loading selection and classifer...')
    f_selection = sigmoid_selector(feat_dim=240)
    f_classifier = EEGNet_model(nb_classes=2, Chans=64, Samples=480, output_activation='softmax')

    print("\n===== Selection Model =====")
    f_selection.summary()
    print("\n===== Classifier Model =====")
    f_classifier.summary()



