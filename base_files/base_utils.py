'''
location:
    base_files/base_utils.py
functions:
    get_mse: MSE
    get_rms: RMS
    get_power: Power
    get_snr: SNR
    reshape_to_single_channel: Reshape
    reshape_to_multi_channels: Reshape
    print_results: Print Results

文件位置:
    base_files/base_utils.py
函数汇总:
    get_mse: MSE
    get_rms: RMS
    get_power: Power
    get_snr: SNR
    reshape_to_single_channel: Reshape
    reshape_to_multi_channels: Reshape
    print_results: 打印结果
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

def reshape_to_single_channel(x,y,samples):
    x = x if isinstance(x, np.ndarray) else x.numpy()
    y = y if isinstance(y, np.ndarray) else y.numpy()
    x, y = x.reshape(-1, samples), y.reshape(-1, samples)
    return x,y
def reshape_to_multi_channels(x,y,channels,samples):
    x = x if isinstance(x, np.ndarray) else x.numpy()
    y = y if isinstance(y, np.ndarray) else y.numpy()
    (x, y) = x.reshape(-1, channels, samples), y.reshape(-1, channels, samples)
    return x,y

def print_results(LIST, multiple_100):
    sub_mean_list = np.mean(LIST, axis=0)
    sub_std_list = np.std(LIST, axis=0)
    sub = 1
    mean_item_list = []
    if multiple_100: # x --> x*100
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

import numpy as np
import tensorflow as tf
if __name__ == '__main__':
    print('loading None in base_files/base_utils...')
