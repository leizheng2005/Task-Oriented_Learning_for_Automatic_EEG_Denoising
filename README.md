# Title

Author: Tian-Yu Xiang†, Zheng Lei†, Xiao-Hu Zhou\*, Hong-Yun Ou, Zeng-Guang Hou\*,

Author Affiliation: Institute of Automation, Chinese Academy of Sciences

E-mail：xiangtianyu2021@ia.ac.cn; xiaohu.zhou@ia.ac.cn; zengguang.hou@ia.ac.cn.

> †  Equally contribution: Tian-Yu Xiang, Zheng Lei. * Corresponding author: Xiao-Hu Zhou, Zeng-Guang Hou.
>
> arXiv submission: August 2025
>
> Journal submission: August 2025
>
> [[Github](link)]  [[arXiv](link)] [[paper](link)] [[中文版](README-CN.md)] 

---
README Structure:

> [[Abstract](##1.Abstract)] [[Method](##2.Method)] [[Implement](##3.Implement)] [[Results](##4.Results)] [[Conclusion](##5.Conclusion)] [[Citation](##6.Citation)]
## 1.Abstract

Current electroencephalography (EEG) denoising methods often rely on manual intervention or clean reference signals, which limit practical deployment. This study introduces a hybrid signal-processing and deep-learning–based framework for automatic EEG denoising guided by task-related information. The signal processing step involves a classical signal-processing algorithm for decomposing EEG recordings into components. The learning-based part involves a selector and a downstream proxy model. The selector predicts retention probabilities for each component, and a denoised signal is reconstructed as a probability-weighted combination. The proxy-task model processes the reconstructed signal, and its performance supervises the selector. The selector and proxy-task model are optimized collaboratively, requiring only task-related labels and no clean EEG references. Experiments on three datasets indicate applicability across paradigms (Results) and noise types (Results). Further analyses show the framework is algorithm-agnostic, accommodating diverse decomposition techniques and network backbones for the selector and proxy-task model. The resulting approach offers a practical EEG denoising solution with potential impact on neuroscience research and EEG-based interaction systems.

## 2.Method

The method consists of three Steps: Pre-training, Collaborated training, and Denoising.

> For details, please refer to the Method section of the paper.

**Step 1：Pre-training**

During pre-training, the feature extractor p is initialized via supervised learning to establish a robust shared representation for both the selector and proxy-task model. This process lets the selector only need to learn to discriminate features related to the task, without requiring the learning of the representation.

**Step 2：Collaborated training**

The second step implements an iterative collaborative optimization between selector and proxy-task model. In each iteration, the selector is optimized under the supervision of proxy-task performance, thereby selecting components that enhance downstream task accuracy. Subsequently, the proxy-task model is refined by minimizing the classification loss computed on the reconstructed EEG signals and their corresponding labels. This collaborative optimization scheme guides the selector toward retaining task-relevant components and discarding noise, thereby achieving EEG denoising.

**Step 3：Denoising**

Following training, raw EEG signals are denoised via three sequential steps. First, operator g(·) decomposes each raw EEG signal into a group of components. The selector then predicts the noise probability of each component. Finally, components are combined based on the corresponding predicted probability to reconstruct the denoised EEG signal for downstream applications.

<img src="figures/pipeline.png" alt="Pipeline" style="zoom:150%;" />


## 3.Implement

A simple implementation consists of three steps: Environment Setup, Pre-training, and Collaborated training.

> For details, please refer to the code section. 
> 
> The Cho2017 dataset with added EOG noise was implemented.

**Step 1：Create conda environment**

```shell
conda env create -f environment.yml
conda activate Ou_tf
```

**Step 2：Pre-training**

```shell
python main_baseline.py
```

**Step 3：Collaborated training**

```shell
python main_framework.py
```

## 4.Results

> For details, please refer to the Experiments section of the paper. This README only presents the tables, where the best performing methods are highlighted in **bold**.

The experiments are designed to answer the following questions:

A.Does the framework work for different paradigms?

B.Does the framework work for different noises?

C.Does the framework retain task-related information during the denoising process?

D.Does the framework achieve a competitive performance with the previous EEG denoising algorithms?

E.Is the framework algorithm-agnostic?

---

We evaluate classification metrics and signal quality evaluation across three datasets and two paradigms, under different noise, backbone networks, and decomposition methods. The experiments are divided into five parts: paradigm, noise, backbone network, decomposition method, and ablation study.

a. Different paradigms: Table 1 (Motor Imagery and SSVEP paradigms)

b. Different noise: Tables 1, 3, 4 (no noise, with EOG noise, with EMG noise)

c. Different decomposition methods: Tables 1–5 (ICA / PCA / SVD)

d. Different backbone networks: Tables 1, 2 (EEGNet, EEGNeX, EEGTCNet, DeepConvNet)

e. Ablation study: Table 5 (random selection fails to improve performance)

---

**Table 1**: Experiments on the Cho2017, Xiang-Data, and Nakanishi2015 datasets without added noise, using different decomposition methods.

> Our framework outperforms both baselines and traditional methods across different paradigms (MI and SSEVP). This answers Questions A and E: it works across paradigms and is applicable with different decomposition methods.

<img src="figures/Table_None_Cho2017_Xiang_Data_Nakanishi2015.png" alt="Table_None_Cho2017_Xiang_Data_Nakanishi2015" style="zoom:150%;" />

---

**Table 2**: Experiments on the Nakanishi2015 dataset without added noise, using different decomposition methods and different backbone networks.

> The results show that framework is algorithm-agnostic, as it can adapt to different backbone networks. This answers Question E.

<img src="figures/Table_Nakanishi2015_EEGNeX_EEGTCNet_DeepConvNet.png" alt="Table_Nakanishi2015_EEGNeX_EEGTCNet_DeepConvNet" style="zoom:150%;" />

---

**Table 3**: Experiments on the Cho2017 dataset with added EOG and EMG noise.

> Our framework effectively denoises in terms of classification metrics. This answers Questions B, C, and E: it works under different noise conditions, preserves more task-related information than other denoising methods, and achieves better performance.

<img src="figures/Table_Cho2017_EOG_and_EMG.png" alt="Table_Cho2017_EOG_and_EMG" style="zoom:150%;" />

---

**Table 4**: Experiments on the Xiang-Data dataset with added EOG and EMG noise.

> On the self-collected dataset, the results are consistent with expectations. This answers Questions B, C, and E, consistent with the conclusions of Table 3.

<img src="figures/Table_Xiang_Data_EOG_and_EMG.png" alt="Table_Xiang_Data_EOG_and_EMG" style="zoom:150%;" />

---

**Table 5**: Ablation study on the Nakanishi2015 dataset using random selection.

> The results show that the improvement is due to effective selection by our framework, not simply data augmentation.

<img src="figures/Table_SSVEP_Random.png" alt="Table_SSVEP_Random" style="zoom:150%;" />


## 5.Conclusion

This study presents a hybrid signal-processing and deep-learning–based framework for automatic EEG denoising. The pipeline begins by decomposing EEG recordings into components using classical signal-processing methods, followed by a learning-based selector that identifies task-related components to reconstruct a denoised signal. The selector is guided by a proxy-task model within a collaborative optimization scheme that requires only task-related labels. The framework is algorithm-agnostic, accommodating diverse decomposition techniques and network backbones. It therefore offers a practical solution for automatic EEG denoising without manual intervention or clean reference signals, with potential impact on EEG-based brain–computer interfaces and neuroscience research. Future work includes validation in online settings and across a broader range of EEG paradigms.

## 6.Citation

BibTeX (arXiv):

```tex

```

