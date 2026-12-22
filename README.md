# FLoKla

**Lysine lactylation site prediction with local biochemical features and extended protein context**

FLoKla ranks candidate lysines by their predicted likelihood of lactylation (Kla). It uses a fixed 41-residue window for classification while allowing the protein language model to draw on sequence context beyond that window.

[![Human and cross-species dataset splits and the two branches of FLoKla feeding a two-layer BiGRU](figures/Figure1_bidir.png)](figures/Figure1_bidir.png)

**Figure 1. Dataset construction and FLoKla architecture.** (A) Human proteins are split by homology group. Non-human proteins are reserved for zero-shot evaluation. (B) FLoKla combines local biochemical features with ProtT5 representations and uses a two-layer BiGRU to predict lactylation at the central lysine.

## How FLoKla works

1. A frozen ProtT5 encoder produces residue-level representations from extended protein sequences. Overlapping segments are averaged at shared residues.
2. A local branch encodes amino acid identity, physicochemical properties and position within the 41-residue window centered on each candidate lysine.
3. FLoKla aligns the two branches by residue and passes their fused representations through a bidirectional gated recurrent unit (BiGRU) to score the candidate site.

## Results

With the classification window held constant, extending the encoding context increased validation ROC-AUC from **0.8401 to 0.8664**. Ablation experiments showed that both branches contributed to prediction.

The balanced human test set contains 1,386 sites from 380 proteins held out from training. The table reports means and sample standard deviations across seeds 42, 123 and 2026.

| Human test metric | Mean | SD |
| --- | ---: | ---: |
| ROC-AUC | 0.8624 | 0.0014 |
| Average precision (AP) | 0.8471 | 0.0007 |

We also evaluated FLoKla on an independent human cohort (PXD060185) and performed zero-shot evaluation across 13 non-human species or strains.

## Repository contents

The repository includes the model and command-line runner, site labels, protein sequences, three trained checkpoints, reference predictions and experiment records. The final configuration is identified as M2-FSWE in the experiment records.

## Environment

The recorded environment was Windows, Python 3.9.13, PyTorch 2.5.1+cu121 and an NVIDIA GeForce RTX 4060 Laptop GPU (8 GB). Start from this folder in a terminal with an activated virtual environment. On Windows, create and activate one with `python -m venv .venv` and `.venv\Scripts\Activate.ps1`.

```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

For CPU-only inference, use the same command with the index ending in `/whl/cpu`. Linux users can activate a virtual environment with `source .venv/bin/activate`. A compatible NVIDIA driver is needed for CUDA. Allow at least 8 GB system RAM and several GB of storage. CPU inference is slower.

## Verify files and recompute metrics

```sh
python -B flokla.py verify
python -B flokla.py replay --cohort all --output replay_output
```

Use a new output directory for each run. The replay command calculates metrics from saved predictions without running the model.

## Model inference

Both `infer` and `train` read precomputed inputs from `features/<cohort>/`. Use aligned `ids.npy`, `physchem.npy`, `prott5.npy` and `valid.npy` arrays or per-protein ProtT5 arrays named by the SHA-256 digest of each protein ID.

```sh
python -B flokla.py infer --cohort test_balanced --device cpu --output human_cpu
python -B flokla.py infer --cohort all --device cuda --output all_cuda
```

`replay` recomputes the nine primary metrics and confusion counts from the reference predictions. `infer` generates new predictions from checkpoints and precomputed inputs. Both produce `per_seed.csv`, `mean_sd.csv` and `reference_deltas.csv`. Output directories must be new. Human training, validation, internal test and PXD060185 use fixed 1:1 cohorts. Cross-species evaluation reports pooled and per-species results at the original class proportions.

## Training

```sh
python -B flokla.py train --seed 42 --output training_seed42
python -B flokla.py train --seed 123 --output training_seed123
python -B flokla.py train --seed 2026 --output training_seed2026
```

Training uses only the fixed Train and Balanced Validation. CUDA training uses FP16 AMP, AdamW (LR 2e-4, weight decay 0.01), batch size 32, BCE with logits, 5 warmup epochs and cosine decay to 1e-6 on a 40-epoch schedule. EMA decay is 0.995. Strict improvements in unrounded validation ROC-AUC select the EMA checkpoint and reset patience 10. Outputs include the best EMA weight file, validation predictions and epoch history. A short smoke run can use `--epochs 1`. The original configuration receipts in `provenance/` are documentary files and have local Windows paths redacted.

## Data and scope

| Dataset | Positives | Candidate negatives | Unique proteins |
|---|---:|---:|---:|
| Human training | 8,888 | 8,888 | 2,353 |
| Human validation | 693 | 693 | 381 |
| Human fixed 1:1 test subset | 693 | 693 | 380 |
| Cross-species natural | 3,794 | 47,114 | 1,779 |
| PXD060185 | 275 | 275 | 212 |

Candidate negatives are unannotated K sites. The Human test cohort is the fixed balanced subset of the historical Human test. The external Human evaluation uses the PXD060185 publisher supplement and the project overlap screens. Complete raw study overlap cannot be independently certified. [PXD060185 source publication](https://doi.org/10.1186/s13046-025-03512-6).

The frozen [ProtT5 encoder](https://huggingface.co/Rostlab/prot_t5_xl_half_uniref50-enc) uses segments of 511 residues with a stride of 383. Device and library versions can affect numerical results.

## Model source layout

- `model_code/flokla_model.py`: FLoKla architecture and forward pass.
- `model_code/local_encoder.py`: construction of the original local encoder components.
- `model_code/local_component_loader.py`: loads the reused upstream definitions and learning-rate scheduler.
- `model_code/local_encoding_reference.py`: original upstream TransKla source, retained byte-for-byte for provenance.

## License

The [MIT License](LICENSE) applies to original FLoKla code and documentation only. It excludes third-party code (including TransKla definitions in `model_code/local_encoding_reference.py`), datasets, reference predictions and model weights. Consult the respective rights holders for terms governing those materials.
