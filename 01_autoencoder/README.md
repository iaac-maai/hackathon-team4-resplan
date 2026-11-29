# 01 · Autoencoder

**Hugging Face model:** https://huggingface.co/iaac-maai/hackathon-team4-resplan-ae

A Conditional Variational Autoencoder (CVAE) trained on residential floor plans from ResPlan. The full description is in the [root README](../README.md).

## Use case

**VAE blend (latent interpolation):** two floor plans are encoded into latent vectors. The steps between the two vectors are decoded into new floor-plan representations, which can be used to explore variations of residential layouts.

## Dataset

| | |
|---|---|
| **Name** | ResPlan |
| **Size** | about 17,000 residential floor plans |
| **Source** | https://github.com/dariabasha/ResPlan (fork of the original release, https://www.kaggle.com/datasets/resplan/resplan) |
| **Licence** | CC BY 4.0 (data), see the [root README](../README.md#dataset-and-licence) |
| **Input** | 14 geometry channels, rasterised to 64 × 64 px, plus 3 conditions (net area, area, wall depth) |

## Which notebook makes which model

| Notebook | What it does | Makes | Used by |
|---|---|---|---|
| [`01_dataset_inspection.ipynb`](notebook/01_dataset_inspection.ipynb) | looks at ResPlan: rooms, sizes, odd plans | figures `00_*` | understanding the data |
| [`01_clean_data.ipynb`](notebook/01_clean_data.ipynb) | repairs shapes, tags plans with problems | `ResPlan_clean.pkl`, [`plan_tags.csv`](plan_tags.csv) | notebooks 03, 04 and 09 |
| [`02_autoencoder_clean_audited.ipynb`](notebook/02_autoencoder_clean_audited.ipynb) | Monday: the CVAE in three sizes (z32, z64, z128), VAE blend | `resplan_cvae.onnx` | [Hugging Face](https://huggingface.co/iaac-maai/hackathon-team4-resplan-ae) |
| [`02_train_ae.ipynb`](notebook/02_train_ae.ipynb) | a first autoencoder on 64 × 64 room maps (a trial) | nothing kept | – |
| [`autoencoder.ipynb`](notebook/autoencoder.ipynb) | the class autoencoder on ResPlan: similarity search and anomaly detection | `anomaly_ae.onnx` | the search server, [`02_model_server/`](../02_model_server/) |
| [`03_make_tensors.ipynb`](notebook/03_make_tensors.ipynb) | room counts, relation matrices, daylight and circulation scores | `search_index.npz` | the search server |
| [`04_layout_generator.ipynb`](notebook/04_layout_generator.ipynb) | the layout model **v1**: room maps of 15,832 clean plans, a conditional VAE, its training | `generator_maps_128px.npz`, `layout_cvae.pt` (v1) | notebook 07 (v1 is the starting point and the baseline of v2) |
| [`05_layout_to_vector.ipynb`](notebook/05_layout_to_vector.ipynb) | step 3: the model's pictures become clean vector plans, rules and score | `layout_core.py` | the layout server |
| [`06_photo_to_silhouette.ipynb`](notebook/06_photo_to_silhouette.ipynb) | step 4: a photo of a hand sketch becomes the silhouette | `layout_core.py` | the layout server |
| `07_layout_generator_v2.ipynb` (removed, [code in the git history](https://github.com/iaac-maai/hackathon-team4-resplan/blob/d32a8ccd1638aa535ab8beaf4e68aeaa44bb6891/01_autoencoder/notebook/07_layout_generator_v2.ipynb)) | the layout model **v2**, the one in the app: trained on Colab (GPU) | `layout_cvae_v2.pt`, its training log ([`results/layout_cvae_v2_training.json`](results/layout_cvae_v2_training.json)), its training chart ([`figures/74_v2_training.png`](figures/74_v2_training.png)), `layout_cvae_config.json` | the layout server, through `02_server/publish.py` → `layout_decoder.onnx` on [Hugging Face](https://huggingface.co/iaac-maai/hackathon-team4-layout-cvae) |
| [`09_test_outlines.ipynb`](notebook/09_test_outlines.ipynb) | **the test**: the deployed ONNX model and rules on 300 test outlines | figures `70`–`73`, [`results/`](results/) | the [root README](../README.md#how-good-the-layouts-are) |

**About notebook 07.** We ran it on Colab with a GPU and took the model from that run, but we did not save the notebook with its outputs. So we removed the unrun copy from the repository; its code is still in the git history: [`07_layout_generator_v2.ipynb`](https://github.com/iaac-maai/hackathon-team4-resplan/blob/d32a8ccd1638aa535ab8beaf4e68aeaa44bb6891/01_autoencoder/notebook/07_layout_generator_v2.ipynb). What the run saved is in this repository: the training chart [`figures/74_v2_training.png`](figures/74_v2_training.png), the per-epoch training log [`results/layout_cvae_v2_training.json`](results/layout_cvae_v2_training.json), and the settings and validation checks in [`02_server/model/layout_cvae_config.json`](../02_server/model/layout_cvae_config.json) (51 epochs, best epoch 36, v1 and v2 on the same requests). The weights (`layout_cvae_v2.pt`) are not in git: the exported decoder is on [Hugging Face](https://huggingface.co/iaac-maai/hackathon-team4-layout-cvae). Notebook 09 runs that deployed ONNX file on test plans. [`08_layout_generator_v3.ipynb`](https://github.com/iaac-maai/hackathon-team4-resplan/blob/4d8f7fc26ca460ee7c676adeac9b210684c0930b/01_autoencoder/notebook/08_layout_generator_v3.ipynb) (v3) was removed too: it is in the git history. v3 was trained but is not in the app. It used the same network as v2 with a different training (129 epochs, best epoch 99, more weight on small rooms, the epoch chosen with the step-3 rules). In our check it got the bedrooms right more often than v2 (53% against 44%), but its five options were almost the same picture (they differ in 8% of the pixels; v2: 54%), and fewer requests got five options (62.5%; v2: 85%). Different options are the point of the app, so we kept v2.

The data is not in this repository: put `ResPlan.pkl` and `split.json` from https://github.com/dariabasha/ResPlan in `data/` at the root.

## Setups compared (same split)

| Model | Latent dimension | Parameters | Test objective | Reconstruction loss | KL divergence |
|---|---:|---:|---:|---:|---:|
| CVAE_z32 | 32 | 1.92M | 205.52 | 205.51 | 7.21 |
| **CVAE_z64** | 64 | 2.32M | **187.84** | 187.82 | 15.88 |
| CVAE_z128 | 128 | 3.11M | 196.96 | 196.94 | 22.79 |

CVAE_z64 has the lowest test objective. A bigger latent space (z128) did not improve the result.

## Results

![Original and reconstructed floor plan](figures/cvae_z64_reconstruction.png)

![CVAE latent interpolation](figures/cvae_z64_latent_blend.png)

![Dataset channels](figures/dataset_channels.png)

| CVAE z32 | CVAE z64 | CVAE z128 |
|---|---|---|
| ![](figures/CVAE_z32_training_history.png) | ![](figures/CVAE_z64_training_history.png) | ![](figures/CVAE_z128_training_history.png) |

These are the Monday CVAEs only. The layout model behind the app, its comparison with v1 and its test are in the [root README](../README.md#the-model) and [`PIPELINE.md`](../PIPELINE.md).

## Limitations

- Reconstructed plans are blurry; doors, windows and walls can be incomplete.
- Generated layouts are not checked against building rules or functional needs.
- The output is a raster image, not editable CAD or BIM geometry.
