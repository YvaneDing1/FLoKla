# FLoKla reproduction package

FLoKla corresponds to the final M2-FSWE configuration. This repository supports metric replay from saved predictions. It contains the three final checkpoints (seeds 42, 123 and 2026), the site and label manifests, protein sequences, and reference predictions.

**Feature cache excluded.** The frozen ProtT5 arrays are not distributed here. Only verify and replay work from a fresh clone. Training and inference require the original features/ directory, including the per-protein arrays. No cache download is currently provided.

## Environment

The recorded environment was Windows, Python 3.9.13, PyTorch 2.5.1+cu121 and an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB). Start from this folder in a terminal with an activated virtual environment. On Windows, create and activate one with `python -m venv .venv` and `.venv\Scripts\Activate.ps1`.

```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only inference, use the same command with the index ending in `/whl/cpu`. Linux users can activate a virtual environment with `source .venv/bin/activate`. A compatible NVIDIA driver is needed for CUDA. With the original cache, no encoder download is required. Allow at least 8 GB system RAM and several GB of storage. CPU inference is slower.

## Verify and run

```sh
python -B flokla.py verify
python -B flokla.py replay --cohort all --output replay_output
```

### Inference with the original feature cache only

```sh
python -B flokla.py infer --cohort test_balanced --device cpu --output human_cpu
python -B flokla.py infer --cohort all --device cuda --output all_cuda
```

`replay` recomputes the nine primary metrics and confusion counts from the reference predictions. `infer` generates new predictions from the bundled checkpoint and inputs. Both produce `per_seed.csv`, `mean_sd.csv` and `reference_deltas.csv`. Output directories must be new. Human training, validation, internal test and PXD060185 use fixed 1:1 cohorts. Cross-species evaluation reports pooled and per-species results at the original class proportions.

## Train with the frozen feature cache

```sh
python -B flokla.py train --seed 42 --output training_seed42
python -B flokla.py train --seed 123 --output training_seed123
python -B flokla.py train --seed 2026 --output training_seed2026
```

Training uses only the fixed Train and Balanced Validation. CUDA training uses FP16 AMP, AdamW (LR 2e-4, weight decay 0.01), batch size 32, BCE with logits, 5 warmup epochs and cosine decay to 1e-6 on a 40-epoch schedule. EMA decay is 0.995. Strict improvements in unrounded validation ROC-AUC select the EMA checkpoint and reset patience 10. Outputs include the best EMA weight file, validation predictions and epoch history. A short smoke run can use `--epochs 1`. The original configuration receipts in `provenance/` are documentary files and have local Windows paths redacted. The portable runner uses the packaged inputs.

## Data and scope

| Dataset | Positives | Candidate negatives | Unique proteins |
|---|---:|---:|---:|
| Human training | 8,888 | 8,888 | 2,353 |
| Human validation | 693 | 693 | 381 |
| Human fixed 1:1 test subset | 693 | 693 | 380 |
| Cross-species natural | 3,794 | 47,114 | 1,779 |
| PXD060185 | 275 | 275 | 212 |

Candidate negatives are unannotated K sites. The Human test cohort is the fixed balanced subset of the historical Human test. The external Human evaluation uses the PXD060185 publisher supplement and the project overlap screens. Complete raw study overlap cannot be independently certified. [PXD060185 source publication](https://doi.org/10.1186/s13046-025-03512-6).

This package reproduces the main model when supplied with the original embeddings of the frozen `Rostlab/prot_t5_xl_half_uniref50-enc` encoder (511 residues, stride 383, overlap averaging). It does not bundle the encoder weights or workflows for adding new proteins, reconstructing raw mass-spectrometry labels, or training other baseline models. Source imports required by FLoKla are included. Before redistribution, check the applicable source data and upstream code terms and include their attribution. Device or library changes can cause small numeric differences.

## Model source layout

- `model_code/flokla_model.py`: FLoKla architecture and forward pass.
- `model_code/local_encoder.py`: construction of the original local encoder components.
- `model_code/local_component_loader.py`: loads the reused upstream definitions and learning-rate scheduler.
- `model_code/local_encoding_reference.py`: original upstream TransKla source, retained byte-for-byte for provenance.
