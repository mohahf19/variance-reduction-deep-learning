# Variance Reduction in Deep Learning with Batches and Fine-Grained Snapshots

Mohamad Fakhouri, Davide Mazzali, Antonino Emanuele Scurria · CS-439 Optimization for Machine Learning, EPFL, spring 2023 · [Report (PDF)](fakhouri_mazzali_scurria.pdf)

Variance-reduced methods such as SVRG and SAGA add a zero-mean correction to each SGD step, so that steps stay closer to the full gradient. They work well on convex problems, but earlier work found that SVRG does not help in deep learning. We test this further on MNIST with a LeNet-5 network (learning rate 0.01, 3,000 steps, 5 runs per setting):

- **Batch size:** we measure how batch size changes the variance reduction of SVRG.
- **C-SAGA (Clustered SAGA):** we propose a SAGA variant that keeps snapshots for clusters of samples. It takes finer snapshots than SVRG without SAGA's memory cost of one stored gradient per sample.

**Findings.** Both methods reduce variance mostly in the first ~500 steps, when the loss falls fastest, and then give almost no gain over SGD for more compute and memory. Finer snapshots do not help: C-SAGA is slightly worse than SVRG on average. This suggests running variance reduction early in training and then switching to plain SGD.

# Results

**SVRG and batch size.** For every batch size, SVRG reduces the variance of the step mostly in the first ~500 steps. After that its variance is about the same as SGD's (report, Fig. 3).

![Ratio of SVRG variance to SGD variance for batch sizes 1, 16, 64 and 128](figures/svrg_variance_by_batch_size.png)

**C-SAGA against SVRG.** With batch size 1, C-SAGA (10 clusters) reduces the variance a little more than SVRG early in training, but less on average, and its training loss is higher (report, Fig. 5).

![Ratio of C-SAGA and SVRG variance to SGD variance, batch size 1](figures/csaga_vs_svrg_variance.png)

Average ratios to SGD over training, batch size 1 (report, Section III-B):

| Method | Training loss / SGD | Variance / SGD |
|---|---|---|
| SVRG | 0.978 | 0.968 |
| C-SAGA | 1.110 | 0.978 |

Values below 1 are better than SGD.

# Environment Setup

Either using conda, mamba, or micromamba, you can create a virtual environment using the given `environment.yml` file. For example, you could run

```
conda env create -f environment.yml
```

which will create an environment called `OptML2023`. You can then activate the environment by

```
conda activate OptML2023
```

which will allow you to run the code in this repository.

# Repository structure

The repository is structured as follows:

```
.
├── README.md
├── compare_{view}.ipynb
├── data
├── environment.yml
├── output
│   ├── convert.py
│   ├── converted
│   └── {algorithm}_runs_bs{bs}_lr{lr}
│       └ {run_id}
├── plot_utils.py
├── pyproject.toml
├── run
│   ├── README.md
│   ├── config.py
│   ├── datasets.py
│   ├── indexed_dataset.py
│   ├── nns.py
│   ├── run_{algorithm}.py
│   ├── {algorithm}.py
│   └── train_utils.py
└── run.ipynb
```

There are three main notebooks:

- `run.ipynb`: This notebook is used to run the algorithms and save the results in the `output` folder.
- `compare_{view}.ipynb`: This notebook is used to compare the results of the algorithms. The `{view}` parameter can be either `batches` or `snapshots`.

The `data` repository contains the dataset that was used for training and evaluation. If empty, the scripts will download the data as well.

The `output` folder contains

- `convert.py`: a script that converts the output of the algorithms to a format that can be used by the `compare_{view}.ipynb` notebooks (some results were dumped as GPU-loaded tensors).
- `{algorithm}_runs_bs{bs}_lr{lr}`: a folder that contains the results of the algorithm `{algorithm}` with batch size `{bs}` and learning rate `{lr}`. Algorithm could be `saga`, `sgd`, or `svrg` (and could have different parameters), `bs` is 1, 16, 64, 128, and `lr` is fixed to be `1e-2`. Each folder contains 5 folders, numbered from 0 to 4 corresponding to the `run_id`.
- `converted`: a folder that contains the converted results. The naming scheme of the folders in this folder is the same as the top directory.

The `plot_utils.py` file contains some utility methods to plot the metrics. `pyproject.toml` contains some settings for `mypy`.

The `run` folder contains:

- `README.md`: a README file that contains the instructions to run training scripts.
- `config.py`: a shared configuration script for all the algorithms.
- `datasets.py`: a script that contains the dataset download methods.
- `indexed_dataset.py`: a script that contains the `IndexedDataset` class.
- `nns.py`: a script that contains the neural network models.
- `run_{algorithm}.py`: a script that contains the training and evaluation loop for the algorithm `{algorithm}`.
- `{algorithm}.py`: a script that contains the implementation of the algorithm `{algorithm}`.
- `train_utils.py`: a script that contains some utility methods for training and evaluation.
