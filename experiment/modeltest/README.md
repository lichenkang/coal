# E2 model architecture tests

These scripts are independent candidate experiments. They reuse the E2 cache,
official train/test split, `type_info` targets, grouped `SampleNumber`
validation, and training-fold-only preprocessing. Results and checkpoints are
written under `experiment/modeltest/output/`; the E2 benchmark outputs are not
modified.

Run from the repository root:

```bash
python -u experiment/modeltest/liquid_network.py --epochs 150
python -u experiment/modeltest/bigru_ablation.py --epochs 150 --variant both
python -u experiment/modeltest/catboost_tree.py --task-type GPU
python -u experiment/modeltest/qml_hybrid.py --epochs 50
```

Each script accepts `--seeds 42 43 44 45 46` to select the five design seeds.
For a smoke test, use `--seeds 42` and `--epochs 1` where supported. Candidate
results are kept in separate model-named output directories.

CatBoost is an optional dependency:

```bash
python -m pip install -r experiment/modeltest/requirements.txt
```

`qml_hybrid.py` implements a small variational circuit using a PyTorch
state-vector simulator. It does not execute on quantum hardware; its result is
an exploratory hybrid-QML comparison, not evidence of a quantum advantage.
Its PCA transform is fitted only on each grouped training fold.

`catboost_tree.py` and `qml_hybrid.py` both use the design's 136 fixed,
label-free curve descriptors. CatBoost selects its iteration count on grouped
training validation before refitting on the complete training split.

The current CoalCurve-ST sequence branch already contains a bidirectional GRU.
`bigru_ablation.py` therefore compares a separate residual-CNN/BiGRU candidate
against the same convolutional encoder without its recurrent layer.
