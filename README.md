# Security Pretrained Transformer and Multiscale CNN for Multiclass Intrusion Detection in IoT and IIoT Networks

Source code for the article *"A Security Pretrained Transformer and Multiscale Convolutional Network for
Multiclass Intrusion Detection in IoT and IIoT Networks"* (M. Sanaullah and D.-S. Jin).

The model processes each network record through three pathways: the record serialized as text and encoded by a
frozen security-pretrained transformer (SecureDeBERTa), a multiscale 1D CNN for the numerical fields, and learned
embeddings for the categorical fields. An attention-gated fusion module combines the three representations for
multiclass classification. The code covers the TON-IoT and Edge-IIoTset benchmarks.

## Folder structure

```
data_preparation/
    prepare_ton_iot.py        combines the 23 TON-IoT network files, makes the 70/30 split, the per-class cap
                              and the test set (and a within-class chronological split)
    feature_ranking.py        random forest / mutual information / correlation ranking of the numerical fields
models/
    hybrid_ids_ton_iot.py     hybrid model on TON-IoT
    hybrid_ids_edge_iiot.py   hybrid model on Edge-IIoTset
baselines/
    frozen_bert_baseline.py   re-implementation of the frozen-BERT framework of Algarni et al. (Sensors, 2026)
analysis/
    statistics.py             mean and standard deviation over seeds; paired comparisons (seed-level
                              t-interval and paired bootstrap)
run_experiments.sh            every hybrid-model configuration for seeds 42, 1 and 7
requirements.txt
```

## Requirements

Python 3.10 and the packages in `requirements.txt`:

```
pip install -r requirements.txt
```

A CUDA GPU is needed to train the hybrid model on the full data sets and to compute the frozen-BERT embeddings;
data preparation, the classifier stage of the frozen-BERT baseline and the analysis run on CPU. If an encoder folder
holds PyTorch weights (`pytorch_model.bin`), PyTorch must also be installed, because the TensorFlow encoder is
loaded from them (or use `--encoder-backend torch`).

## Data and encoders

- **TON-IoT** (network data, 23 `Network_dataset_*.csv` files): https://research.unsw.edu.au/projects/toniot-datasets
- **Edge-IIoTset** (`DNN-EdgeIIoT-dataset.csv`): https://doi.org/10.21227/mbc1-1h68
- **SecureDeBERTa** (`ehsanaghaei/SecureDeBERTa`, revision 7172a8b), archived at https://zenodo.org/records/21268753.
  Download it and set `SECUREDEBERTA_PATH` to its folder, or pass `--encoder-path`.
- DeBERTa-v3-base (`microsoft/deberta-v3-base`) and SecureBERT (`ehsanaghaei/SecureBERT`) are loaded from
  Hugging Face.

## Usage

1. **Prepare the data**

   ```
   python data_preparation/prepare_ton_iot.py --raw-dir <folder with Network_dataset_*.csv> --out-dir data \
       --original-test-file <TON-IoT test file of the original submission>
   cp <path>/DNN-EdgeIIoT-dataset.csv data/
   ```

   The script checks the TON-IoT test set against the expected per-class counts (488,162 records) and stops if
   they differ. The chronological split needs the TON-IoT test file of the original submission (538,917 records,
   available from the corresponding author on request); without `--original-test-file` it is skipped.

   The numerical fields of the CNN pathway were chosen with `data_preparation/feature_ranking.py`, which ranks the
   fields on the training records:

   ```
   python data_preparation/feature_ranking.py --dataset ton_iot --csv data/ton_iot_train.csv
   python data_preparation/feature_ranking.py --dataset edge_iiot --csv data/DNN-EdgeIIoT-dataset.csv --seed 42
   ```

2. **Train and evaluate the hybrid model** (one run per seed)

   ```
   export SECUREDEBERTA_PATH=<folder of the SecureDeBERTa encoder>
   python models/hybrid_ids_ton_iot.py --seed 42
   python models/hybrid_ids_edge_iiot.py --seed 42
   ```

   Main options:

   | Option | Values |
   |---|---|
   | `--encoder` | `securedeberta` (default), `debertav3`, `securebert` |
   | `--fusion` | `attention` (default), `concat`, `average` |
   | `--no-text` | remove the text pathway |
   | `--imbalance` | `smotenc` (default), `classweight`, `oversample` |
   | `--split chronological` | TON-IoT only: within-class chronological split |
   | `--no-host-fields` | Edge-IIoTset only: host fields replaced by 0.0.0.0 |
   | `--robustness` | also evaluate test-time perturbations of the numerical and categorical inputs |
   | `--quick-test` | 2% of the data and one epoch per phase, to check the setup (saved under `<run>_quicktest`) |
   | `--skip-existing` | do nothing if the run has already been completed |
   | `--data-dir`, `--results-dir`, `--cache-dir` | input, output and cache folders (`data`, `results`, `cache`) |

   Each run first draws a stratified 20% validation split from the training records. Class imbalance is handled
   in the remaining training records only: SMOTE-NC raises the MITM class to the size of the Injection (TON-IoT) or
   XSS (Edge-IIoTset) class, and the synthetic records are serialized to text like real records. The scaler and
   the categorical encoders are fitted on the original training records. The frozen encoder's [CLS] vectors are
   computed once per distinct record and cached in `cache/`. Training uses three learning-rate phases (5, 8 and
   7 epochs); the checkpoint with the highest validation macro-F1 is evaluated once on the test set.

3. **Frozen-BERT baseline** (re-implementation of Algarni et al., on the same splits and seeds)

   The first stage computes the BERT embeddings once per dataset and variant (GPU); the second fits the
   classifier for one seed (CPU).

   ```
   python baselines/frozen_bert_baseline.py embed --dataset ton
   python baselines/frozen_bert_baseline.py fit --dataset ton --seed 42
   python baselines/frozen_bert_baseline.py embed --dataset edge --variant no_hosts
   python baselines/frozen_bert_baseline.py fit --dataset edge --seed 42 --variant no_hosts
   ```

   | `--variant` | Input |
   |---|---|
   | `full` (default) | all fields, including the source and destination addresses |
   | `no_hosts` | source and destination addresses written as 0.0.0.0 |
   | `model_inputs` | TON-IoT only: the 13 input fields of the hybrid model |
   | `numeric_only` | numerical and Boolean fields only, without the text embedding |

4. **All configurations and summary**

   `run_experiments.sh` runs the 60 hybrid-model runs (20 per seed), the proposed model first. Completed runs
   are skipped, so the script can be started again after an interruption; each run writes its output to
   `logs/<dataset>_<run>.log`, and a failed run is listed in `logs/failed.txt` while the others continue. The
   folders can be changed with `DATA_DIR`, `RESULTS_DIR`, `CACHE_DIR` and `LOG_DIR`.

   ```
   bash run_experiments.sh
   python analysis/statistics.py summary --results-dir results
   python analysis/statistics.py compare results/ton_iot/securedeberta_attention_smotenc \
                                         results/ton_iot/notext_attention_smotenc --bootstrap 10000
   ```

## Outputs

Every run writes `results/<dataset>/<run>/seed<seed>/`:

- `predictions.npz`: true labels, predicted labels and class probabilities of the test records
- `metrics.json`: accuracy, balanced accuracy, macro- and weighted-F1, per-class precision, recall and F1, the
  confusion matrix, the selected checkpoint and the validation macro-F1 of every epoch

The split indices, logs, per-seed results, test-set predictions and trained weights of the runs reported in the
article are available from the corresponding author on request.

## License

MIT License (see `LICENSE`). SecureDeBERTa is distributed by its author under the CC BY-ND 4.0 license.

## Contact

Muhammad Sanaullah (ksm5002095@mail.ulsan.ac.kr), Dong-Sup Jin (dsjin@ulsan.ac.kr), University of Ulsan.
