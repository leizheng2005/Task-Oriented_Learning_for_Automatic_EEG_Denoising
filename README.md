# Task-Oriented Learning for Automatic EEG Denoising

Authors: Tian-Yu Xiang†, Zheng Lei†, Xiao-Hu Zhou\*, Mei-Jiang Gui, Xiao-Liang Xie, Shi-Qi Liu, Hong-Yun Ou, Xin-Zheng Huang, Xin-Yi Fu, Zeng-Guang Hou\*

Affiliation: Institute of Automation, Chinese Academy of Sciences

Code-related Questions: If you have any questions regarding the code or its implementation, please contact: leizheng2005@gmail.com

> †  Equally contribution: Tian-Yu Xiang(xiangtianyu2021@ia.ac.cn), Zheng Lei(leizheng2005@gmail.com). * Corresponding author: Xiao-Hu Zhou(xiaohu.zhou@ia.ac.cn), Zeng-Guang Hou(zengguang.hou@ia.ac.cn).
>
> [arXiv](https://arxiv.org/abs/2509.14665) submission: 2025.09.18
> 
> Published by [IEEE TIM](https://ieeexplore.ieee.org/document/11420948): 2026.03.04
> 
> [[doi](https://doi.org/10.1109/TIM.2026.3667226)] [[github](https://github.com/leizheng2005/Task-Oriented_Learning_for_Automatic_EEG_Denoising)] [[arXiv](https://arxiv.org/abs/2509.14665)] [[paper](https://ieeexplore.ieee.org/document/11420948)]] 

---
README Structure:

> [[Abstract](##1.Abstract)] [[Method](##2.Method)] [[Implement](##3.Implement)] [[Results](##4.Results)] [[Conclusion](##5.Conclusion)] [[Citation](##6.Citation)]
## 1.Abstract

Electroencephalography (EEG) denoising methods
typically depend on manual intervention or clean reference
signals. This work introduces a task-oriented learning framework
for automatic EEG denoising with only task labels without clean
reference signals. EEG recordings are first decomposed into
components based on blind source separation (BSS) techniques.
A learning-based selector then assigns a retention probability
to each component, and the denoised signal is reconstructed
as a probability-weighted combination. A downstream proxy task model evaluates the reconstructed signal, with its task loss
supervising the selector in a collaborative optimization scheme
that relies solely on task labels, eliminating the need for clean
EEG references. Experiments on three datasets, covering two
paradigms and multiple noise conditions, demonstrate average gains of 2.59% in task accuracy and 0.80 dB in signal-to-noise ratio under standard signal-quality metrics. Further
analyses demonstrate that the task-oriented learning framework
is algorithm-agnostic, as it accommodates diverse decomposition
techniques and network backbones for both the selector and the
proxy model. These results indicate the proposed framework can
denoise EEG using only task labels, supporting its potential utility
in neuroscience research and EEG-based interaction systems.

## 2.Method

> For details, please refer to the Method section of the paper.

The proposed task-oriented learning framework for automatic EEG denoising is model-agnostic (Fig.1) and can
be realized with different BSS decomposition algorithms &
network architectures.

<img src="figures/pipeline.png" alt="Pipeline" style="display: block; margin: 0 auto;">

The optimization procedure is presented in Algorithm 1,
which consists of two stages: pre-training and collaborative
optimization.

<img src="figures/Algorithm1.png" alt="Algorithm1" style="display: block; margin: 0 auto;">


**Step 1：Pre-training**

During pre-training, the feature extractor q is
initialized via supervised learning to establish a robust shared
representation for both the selector and proxy-task model. This
process lets the selector focus on the discriminative features
related to the task.

**Step 2：Collaborated training**

The second stage performs collaborative optimization between the selector and the proxy-task model. The selector is
updated under proxy-task supervision to favor components that
improve downstream task accuracy. The proxy-task model is
then refined by minimizing the classification loss computed
on the reconstructed EEG signals. This collaborative scheme
guides the selector to retain task-relevant components while
suppressing noise, achieving EEG denoising.

**Step 3：Denoising**

Following training, raw EEG signals are denoised in two
stages (Fig. 1, right). Stage 1 (Decomposition): the operator
g(·) decomposes each raw EEG signal \( X ) into a set of components \( \{C_i\} \). Stage 2 (Reconstruction): the selector predicts
the retention probability of each component, and the denoised
EEG signal \( X \) is reconstructed as a probability-weighted
combination of the components for downstream applications.
The detailed process can be found in Algorithm 2.

<img src="figures/Algorithm2.png" alt="Algorithm2" style="display: block; margin: 0 auto;">


## 3.Implement

A simple implementation consists of three steps: Environment Setup, Pre-training, and Collaborated training.

> For details, please refer to the code section. 
> 
> The motor imagery dataset with added EOG noise was implemented.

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

The experiments are designed for the following questions:

- Does the framework work for different paradigms?

- Does the framework work for different noise?

- Does the framework achieve a competitive performance with the previous EEG denoising algorithms?

- Does the framework retain task-related information during the denoising process?

---

Comparison of EEG signals before denoising (Baseline) and after applying the proposed task-oriented learning framework with different decompositions
(Ours-ICA/PCA/SVD).

<img src="figures/figure2.png" alt="figure2" style="display: block; margin: 0 auto;">


---

To provide a comprehensive evaluation of the proposed framework, experiments are conducted from multiple perspectives, including paradigm generalization, noise robustness, decomposition strategies, backbone architectures, and signal quality levels. Furthermore, ablation studies are performed to investigate the contribution of each component.

- Different paradigms: Table 2,3,4,6 (Motor Imagery，Motor execution，and SSVEP paradigms)

- Different noise: Table 2,3,4,6 (no noise, with EOG noise, with EMG noise)

- Different methods: Table 2,3,4 (ICA,PCA,SVD,1D-ResCNN,DuoCL,EEGDNet,EEGANet,STFNet,IC-U-Net and Ours-ICA/PCA/SVD)

- Different decomposition methods: Table 2,3,4,5,6,7,9,10 and Figure 3 (ICA / PCA / SVD)

- Different backbone networks: Table 2,9 (EEGNet, EEGNeX, EEGTCNet, DeepConvNet)

- Different SNR: Figure 3 ( 11 noise levels)

- Ablation study: Table 5,6,7


---

**Table 2**: Experimental results for denoising inherent instrumental and environmental noise.

<img src="figures/table2.png" alt="Table2" style="display: block; margin: 0 auto;">


---

**Table 3**: Experimental results for denoising EOG noise.

<img src="figures/table3.png" alt="Table3" style="display: block; margin: 0 auto;">


---

**Table 4**: Experimental results for denoising EMG noise.

<img src="figures/table4.png" alt="Table4" style="display: block; margin: 0 auto;">


---

**Table 5**: Ablation study on the SSVEP dataset using random selection.

<img src="figures/table5.png" alt="Table5" style="display: block; margin: 0 auto;">

---

**Table 6**: Ablation study on collaborative optimization with stabilization techniques.

<img src="figures/table6.png" alt="Table6" style="display: block; margin: 0 auto;">


---

**Table 7**: Ablation of the shared feature extractor for the classifier and selector.

<img src="figures/table7.png" alt="Table7" style="display: block; margin: 0 auto;">

---

**Table 8**: Sensitivity analysis of the number of decomposition components.

<img src="figures/table8.png" alt="Table8" style="display: block; margin: 0 auto;">

---

**Table 9**: Experiments on the SSVEP dataset without added noise, using different decomposition methods and different backbone networks.

<img src="figures/table9.png" alt="Table9" style="display: block; margin: 0 auto;">

---

**Table 10**: Experimental results for denoising EOG and EMG noise.

<img src="figures/table10.png" alt="Table10" style="display: block; margin: 0 auto;">


---

**Figure 3**: Experimental results for different SNR.

<img src="figures/figure3.png" alt="figure3" style="display: block; margin: 0 auto;">



## 5.Conclusion

This study presents a task-oriented learning framework for
automatic EEG denoising that uses task labels without clean
reference EEG signals. The procedure decomposes the EEG
into components with BSS methods, applies a learning-based
selector to assign retention probabilities, and reconstructs a
denoised signal as a probability-weighted combination. The
supervision is achieved by a proxy-task model under a collaborative optimization scheme that relies solely on task labels.
The compatibility of the task-oriented learning framework
with multiple decomposition strategies and network backbones
indicates broad applicability. These properties enable practical
denoising without manual intervention or clean references and
suggest an impact for EEG-based brain-computer interfaces
and neuroscience research. Moreover, the task-oriented learning framework may be extended to other bio-signal modalities
for denoising.

## 6.Citation

BibTeX (IEEE TIM):

```tex
@ARTICLE{11420948,
  author={Xiang, Tian-Yu and Lei, Zheng and Zhou, Xiao-Hu and Gui, Mei-Jiang and Xie, Xiao-Liang and Liu, Shi-Qi and Ou, Hong-Yun and Huang, Xin-Zheng and Fu, Xin-Yi and Hou, Zeng-Guang},
  journal={IEEE Transactions on Instrumentation and Measurement}, 
  title={Task-Oriented Learning for Automatic EEG Denoising}, 
  year={2026},
  volume={75},
  number={},
  pages={1-15},
  keywords={Electroencephalography;Noise reduction;Brain modeling;Feature extraction;Training;Optimization;Collaboration;Noise measurement;Autoencoders;Signal processing algorithms;Electroencephalogram (EEG) analysis;signal denoise},
  doi={10.1109/TIM.2026.3667226}}
```

