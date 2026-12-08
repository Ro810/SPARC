# SPARC: Spectral Cross-Channel Residual Correction for Global Temporal Retrieval

Official PyTorch code of **SPARC** (*Spectral Partial-channel Adaptive Residual Correction*), a lightweight cross-channel correction module for the Global Temporal Retriever (GTR, ICLR 2026) in multivariate time series forecasting.

GTR stores a learned global cycle and retrieves the phase-aligned segment for each input window, but it processes every channel independently. SPARC adds cross-channel information on top of a trained GTR:

1. **Band splitting.** Each channel of the GTR representation is split into four frequency bands, so `C` channels become `4C` virtual channels.
2. **Adaptive latent-group channel mixing.** For each sample and each time patch, the virtual channels are softly assigned to `K = 8` learned latent groups, so each channel only receives information from channels similar to it. The cost is linear in the number of channels.
3. **Residual training.** The module outputs an additive correction through a zero-initialized decoder. It is trained on top of a trained GTR, which is frozen for the first three epochs. The model therefore starts exactly at GTR, and the selected checkpoint never has a larger validation error than GTR.

SPARC adds only **1,841 parameters**, independent of the number of channels, and uses **one configuration for all datasets**.

## Main results

Test MSE / MAE, look-back window 96, averaged over four horizons and three seeds (2024, 2025, 2026). GTR is rerun with this code and the MSE loss, as in the original paper. SPARC is trained with the FD-L1 loss (`--loss mae --loss_freq 0.5`).

| Dataset | Channels | GTR (MSE / MAE) | SPARC (MSE / MAE) | MSE reduction |
|---|---:|---|---|---:|
| ETTh1 | 7 | 0.442 / 0.435 | **0.426 / 0.427** | 3.5% |
| ETTh2 | 7 | 0.378 / 0.402 | **0.364 / 0.390** | 3.6% |
| ETTm1 | 7 | 0.366 / 0.389 | **0.365 / 0.382** | 0.4% |
| ETTm2 | 7 | 0.270 / 0.316 | **0.262 / 0.306** | 3.2% |
| Weather | 21 | 0.241 / 0.269 | **0.239 / 0.264** | 0.8% |
| Solar | 137 | **0.199** / 0.251 | 0.200 / **0.238** | −0.2% |
| PEMS03 | 358 | 0.088 / 0.189 | **0.086 / 0.185** | 2.7% |
| PEMS04 | 307 | 0.088 / 0.192 | **0.078 / 0.177** | 11.8% |
| PEMS07 | 883 | 0.078 / 0.171 | **0.070 / 0.159** | 9.4% |
| PEMS08 | 170 | 0.147 / 0.228 | **0.118 / 0.199** | 20.2% |

On the four PEMS datasets, SPARC also reduces MSE by 23.7–33.5% relative to GTA, the channel-mixing variant proposed by the GTR authors. All 560 runs behind the tables of the paper are in [`paper_results/runs.jsonl`](paper_results/runs.jsonl). To print the averages:

```bash
python utils/summarize.py
```

## Repository structure

```
models/SPARC.py            SPARC module (band splitting, latent-group mixing, zero decoder) on GTR
models/GTR.py              GTR (official code); --gtr_agg 1 gives GTA
models/GTRDLinear.py       GTR on DLinear,      --host_sparc 1 attaches SPARC
models/GTRiTransformer.py  GTR on iTransformer, --host_sparc 1 attaches SPARC
exp/exp_main.py            training loop; warm start and frozen phase of residual training
utils/losses.py            MSE and the FD-L1 loss
utils/run_experiments.py   runs every experiment of the paper (resumable)
utils/summarize.py         averages a runs.jsonl file per dataset and variant
utils/make_figures.py      Figure 1 (sensor correlation in the lowest and highest band)
tests/                     unit tests (start at GTR, 1,841 parameters, equivariance, staged training)
paper_results/runs.jsonl   results reported in the paper
```

## Getting started

### Installation

```bash
conda create -n sparc python=3.10
conda activate sparc
pip install torch            # pick the build that matches your CUDA version
pip install -r requirements.txt
```

### Data

Download the standard benchmark files used by GTR and iTransformer (ETT, Weather, Electricity, Traffic, Solar and PEMS) and place them in `./dataset/`:

```
dataset/ETTh1.csv  ETTh2.csv  ETTm1.csv  ETTm2.csv  weather.csv  electricity.csv
        traffic.csv  solar_AL.txt  PEMS03.npz  PEMS04.npz  PEMS07.npz  PEMS08.npz
```

### Reproduce the paper

The runner applies the GTR hyperparameters of each dataset and the shared SPARC configuration. A SPARC run first needs the trained GTR checkpoint of the same dataset, horizon and seed (Stage 1); the runner trains it automatically if it is missing. Results are appended to `results/runs.jsonl`.

| Variant | Meaning | Paper |
|---|---|---|
| `GTR` | GTR rerun, MSE loss | Tables 2–5 |
| `GTR-FDL1` | GTR with the FD-L1 loss (Stage 1 of SPARC) | Table 5 |
| `SPARC` | SPARC, FD-L1 loss, warm-started from `GTR-FDL1` | Tables 2–5 |
| `SPARC-MSE` | SPARC, MSE loss, warm-started from `GTR` | Tables 5–6 |
| `GTA` | GTA of the GTR authors, MSE loss | Table 6 |
| `GTR-DLinear`, `SPARC-DLinear` | DLinear backbone with GTR, then with SPARC | Table 7 |
| `GTR-iTransformer`, `SPARC-iTransformer` | iTransformer backbone with GTR, then with SPARC | Table 7 |

```bash
# main results (Tables 2-4)
python utils/run_experiments.py --variants GTR,SPARC
# loss ablation (Table 5) and comparison with GTA (Table 6)
python utils/run_experiments.py --variants GTR-FDL1,SPARC-MSE
python utils/run_experiments.py --variants GTA --only PEMS03,PEMS04,PEMS07,PEMS08
# plug-in study (Table 7)
python utils/run_experiments.py --only PEMS03,PEMS04 --seeds 2024 \
    --variants GTR-DLinear,SPARC-DLinear,GTR-iTransformer,SPARC-iTransformer
```

Use `--only` to select datasets, `--seeds` and `--pred_lens` to select runs.

### Train a single model

Stage 1 trains GTR; Stage 2 loads it and trains SPARC (GTR frozen for 3 epochs, then joint training):

```bash
python run.py --is_training 1 --model_id gtr --model GTR --data PEMS --root_path ./dataset/ \
  --data_path PEMS08.npz --features M --seq_len 96 --pred_len 12 --enc_in 170 --cycle 288 \
  --use_revin 1 --batch_size 32 --learning_rate 0.003 --loss mae --loss_freq 0.5 --random_seed 2024

python run.py --is_training 1 --model_id sparc --model SPARC --data PEMS --root_path ./dataset/ \
  --data_path PEMS08.npz --features M --seq_len 96 --pred_len 12 --enc_in 170 --cycle 288 \
  --use_revin 1 --batch_size 32 --learning_rate 0.003 --loss mae --loss_freq 0.5 --random_seed 2024 \
  --init_from checkpoints/gtr_GTR_PEMS_ftM_sl96_pl12_cycle288_seed2024/checkpoint.pth \
  --freeze_base_epochs 3
```

The SPARC hyperparameters default to the paper configuration: `--sparc_bands 4 --sparc_patch_len 16 --sparc_dim 32 --sparc_latents 8 --sparc_temperature 0.2 --sparc_dropout 0.1`. Validation is evaluated on all windows in a fixed order (`--val_fixed 1`), for every model including GTR.

### Tests

```bash
python -m pytest tests
```

## Acknowledgements

This code is built on the official GTR implementation. We thank its authors for releasing it:

```bibtex
@inproceedings{cao2026gtr,
  title={Enhancing Multivariate Time Series Forecasting with Global Temporal Retrieval},
  author={Fanpu Cao and Lu Dai and Jindong Han and Hui Xiong},
  booktitle={The Fourteenth International Conference on Learning Representations},
  year={2026},
  url={https://openreview.net/forum?id=QUJBPSfyui}
}
```

## License

Apache License 2.0, as the original GTR code (see [LICENSE](LICENSE)).
