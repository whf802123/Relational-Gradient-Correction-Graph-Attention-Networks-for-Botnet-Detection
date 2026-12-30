# RGC-GAT: Relational Gradient Correction Graph Attention Networks for Botnet Detection

This repository contains the implementation of **RGC-GAT**, the proposed method for incremental botnet detection, together with comparative and ablation experiments on CTU-13 and IoT-23.

## 1. Proposed method

RGC-GAT combines correlation-based graph construction and graph attention with relational gradient correction. The implementation includes a Hessian-vector-product correction, replay, and attention-entropy regularization. The two main experiment scripts are:

- [RGC-GAT on CTU-13](experiments/main/RGC-GAT-CTU13.py)
- [RGC-GAT on IoT-23](experiments/main/RGC-GAT-IoT23.py)

## 2. Repository structure

```text
.
├── experiments/
│   ├── main/              # Proposed RGC-GAT (2 scripts)
│   ├── baselines/         # Comparative methods (24 scripts)
│   ├── ablation/          # Component ablations (8 scripts)
│   └── graph_similarity/ # Alternative graph construction (4 scripts)
├── data/
│   └── README.md          # Input preparation and expected CSV files
├── requirements.txt
└── README.md
```

## 3. Datasets and setup

Install the dependencies in a Python environment compatible with the package versions in [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

Place the prepared datasets in the following locations:

| Dataset | Input file | Task |
| --- | --- | --- |
| CTU-13 | `data/CTU13.csv` | Binary classification (normal vs. botnet) |
| IoT-23 | `data/iot23_combined_new.csv` | Multi-class network traffic classification |

See [data preparation](data/README.md) for the expected input schemas. Dataset files and the original raw-to-CSV conversion pipeline are not included in this repository. The scripts accept prepared CSV inputs, not raw packet captures or Zeek log directories.

## 4. Run the experiments

Run these commands from the repository root. The dataset paths are resolved relative to the repository, so no machine-specific path changes are required.

### RGC-GAT (main experiments)

```bash
python experiments/main/RGC-GAT-CTU13.py
python experiments/main/RGC-GAT-IoT23.py
```

The main scripts use stratified 70/15/15 train/validation/test splits, a window size of 1,000, a progressive batch size of 100, and seed 42. IoT-23 also applies class filtering and sampling as defined in its script. CUDA is selected when available.

### Comparative methods

The [baseline directory](experiments/baselines/) contains the CTU-13 and IoT-23 experiments for **CA-DGCL, DSLR, DW-GAT, EvolveGCN, GCAL, GSIP, LIGHTGNTK, LTF, PDGNN, PUMA, TACO, and Trace**. Each has a corresponding `-CTU13.py` and `-IoT23.py` entry point.

```bash
python experiments/baselines/EvolveGCN-CTU13.py
python experiments/baselines/EvolveGCN-IoT23.py
```

### Ablation studies

The [ablation directory](experiments/ablation/) contains variants named without Entropy, without GAT, without RGC, and without Replay, for both datasets.

```bash
python experiments/ablation/without-RGC-CTU13.py
python experiments/ablation/without-RGC-IoT23.py
```

### Graph similarity experiments

The [graph similarity directory](experiments/graph_similarity/) contains the cosine similarity and Euclidean distance variants, for comparison with the correlation-based graph construction in RGC-GAT.

```bash
python experiments/graph_similarity/Cosine-CTU13.py
python experiments/graph_similarity/Euclidean-IoT23.py
```

## 5. Evaluation

The main scripts report classification metrics including accuracy, precision, recall, F1-score, and ROC-AUC, as well as confusion matrices and incremental-window analysis. Plotting and reporting behavior follow each experiment script. Baseline and ablation scripts retain their own original configurations.

The directory reorganization preserves the existing model, training, and evaluation logic; only the input file paths and script locations have changed.
