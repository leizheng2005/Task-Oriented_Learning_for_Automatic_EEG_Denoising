'''
location:
    base_utils.py
functions:
    get_mse: MSE
    get_rms: RMS
    get_power: Power
    get_snr: SNR
    print_results: Print Results

文件位置:
    base_utils.py
函数汇总:
    get_mse: MSE
    get_rms: RMS
    get_power: Power
    get_snr: SNR
    print_results: 打印结果
'''
import math
import numpy as np
import tensorflow as tf
from scipy.signal import welch
'''
一、打印需要的六个参数
'''
def print_results(LIST, multiple_100):
    # print results
    sub_mean_list = np.mean(LIST, axis=0)
    sub_std_list = np.std(LIST, axis=0)
    sub = 1
    mean_item_list = []
    if multiple_100:
        for mean_item, std_item in zip(sub_mean_list, sub_std_list):
            print(f'sub {sub}: {mean_item*100:.4f} ± {std_item*100:.4f}')
            mean_item_list.append(mean_item*100)
            sub +=1
        all_sub_mean = np.mean(np.mean(LIST, axis=0), axis=0)
        all_sub_std = np.std(np.mean(LIST, axis=0), axis=0)
        print(f'avg  : {all_sub_mean*100:.4f} ± {all_sub_std*100:.4f}')

    else:
        for mean_item, std_item in zip(sub_mean_list, sub_std_list):
            print(f'sub {sub}: {mean_item:.4f} ± {std_item:.4f}')
            sub +=1
        all_sub_mean = np.mean(np.mean(LIST, axis=0), axis=0)
        all_sub_std = np.std(np.mean(LIST, axis=0), axis=0)
        print(f'avg  : {all_sub_mean:.4f} ± {all_sub_std:.4f}')

    print('===========================')
    return mean_item_list

'''
二、get各类指标参数。有些其他最后也没用，就放这里了，主要用mse及snr。
共实现了以下指标：
mse
rmse， 这个加噪的时候需要用，不要删掉了
power, 计算snr需要用。
snr。
'''
def get_mse(clean, denoise):
    clean = tf.cast(clean, tf.float32)
    denoise = tf.cast(denoise, tf.float32)
    return tf.reduce_mean(tf.square(clean - denoise))

def get_rms(x):
    return tf.sqrt(tf.reduce_mean(tf.square(x)))

def get_power(x):
    return tf.reduce_sum(tf.square(x), axis=[1,2])

def get_snr(clean, denoise):
    clean = tf.cast(clean, tf.float32)
    denoise = tf.cast(denoise, tf.float32)

    noise = denoise - clean
    power_clean = get_power(clean)
    power_noise = get_power(noise)
    power_ratio = power_clean / (power_noise)
    snr = 10*tf.math.log(power_ratio)/tf.math.log(tf.constant(10.0))

    return tf.reduce_mean(snr)


