---
license: mit
library_name: onnxruntime
pipeline_tag: image-to-image
tags:
  - conditional-variational-autoencoder
  - floor-plan-generation
  - architecture
  - resplan
  - onnx
  - iaac-maai
  - ai-methods-1
datasets:
  - resplan
---

# Sketcheat layout model: LayoutCVAE v2 (decoder, ONNX)

The model behind [Sketcheat](https://sketcheat-team4.pages.dev): given the outline of a flat, its area, the number of bedrooms and whether it has a balcony, it draws a room layout inside the outline. Every set of 32 random numbers gives another layout. This is the decoder that the [layout server](https://team4-layout-server.onrender.com) runs on Render; the server downloads `layout_decoder.onnx` from this repository when it starts.

**Team 4:** Daria Basha, Fawad Saleem, Hetashri Kalyani, Luis Wulf · AI Methods I, hackathon, IAAC MaAI 2026/27 · Code: [github.com/iaac-maai/hackathon-team4-resplan](https://github.com/iaac-maai/hackathon-team4-resplan)

![Three test plans next to the model's best option, and three requests that failed](https://raw.githubusercontent.com/iaac-maai/hackathon-team4-resplan/main/01_autoencoder/figures/72_test_examples.png)

## What it generates

Eight maps of 128 × 128 pixels, one per channel, each value between 0 and 1: `living`, `bedroom`, `bathroom`, `kitchen`, `balcony`, `wall`, `door`, `window`. The pixel's room is the channel with the highest value. The maps are a zoning, not a finished plan: in the app, written rules (step 3 in [`PIPELINE.md`](https://github.com/iaac-maai/hackathon-team4-resplan/blob/main/PIPELINE.md)) straighten the rooms, add walls, doors and windows, drop the layouts that break them and keep the five best.

## Inputs

| Name | Shape | What it is |
|---|---|---|
| `z` | `n × 32` | random numbers from a standard normal distribution: one layout per row |
| `s` | `n × 1 × 128 × 128` | the silhouette of the flat: 1 inside, 0 outside. Turned 90° if taller than wide, scaled to fit with a 5% margin, y pointing down (see `layout_cvae_config.json`) |
| `c` | `n × 7` | the brief: bedrooms one-hot (1, 2, 3, 4, 5+), balcony (0 or 1), and (log(area in m²) − 4.8303) / 0.3944 |

Output: `maps`, `n × 8 × 128 × 128`.

## How it was trained

- **Data:** [ResPlan](https://github.com/dariabasha/ResPlan) (CC BY 4.0), 17,000 residential plans; 15,832 after cleaning (outliers with no kitchen, over 300 m² or under 30 m² removed). Split by plan: 12,682 train, 1,580 validation, 1,570 test. Augmentation: random flips.
- **Network:** a conditional VAE. The encoder (training only) sees the room maps, the silhouette and the brief; the decoder sees z, the silhouette at 8 to 128 px and the brief. In v2 the brief reaches every decoder block through FiLM (a learned scale and shift per channel).
- **Loss:** binary cross-entropy + Dice on the 8 maps, + β · KL with β = 0.008 and free bits 0.1.
- **Training:** Colab GPU, 51 epochs, best validation epoch 36. Notebook: [`07_layout_generator_v2.ipynb`](https://github.com/iaac-maai/hackathon-team4-resplan/blob/d32a8ccd1638aa535ab8beaf4e68aeaa44bb6891/01_autoencoder/notebook/07_layout_generator_v2.ipynb). Training chart and per-epoch log: [`74_v2_training.png`](https://github.com/iaac-maai/hackathon-team4-resplan/blob/main/01_autoencoder/figures/74_v2_training.png), [`layout_cvae_v2_training.json`](https://github.com/iaac-maai/hackathon-team4-resplan/blob/main/01_autoencoder/results/layout_cvae_v2_training.json). Exported to ONNX (opset 17) with [`02_server/publish.py`](https://github.com/iaac-maai/hackathon-team4-resplan/blob/main/02_server/publish.py).

## How good it is

On the same validation requests (from `layout_cvae_config.json`):

| | v1 | **v2 (this model)** |
|---|---|---|
| raw pictures with the right number of bedrooms | 35% | 46% |
| usable pictures of 30, after the rules | 7.8 | 9.25 |
| requests with 5 options | 85% | 92.5% |

On **300 outlines of the test split** with the rules of the app ([`09_test_outlines.ipynb`](https://github.com/iaac-maai/hackathon-team4-resplan/blob/main/01_autoencoder/notebook/09_test_outlines.ipynb)): 91% of the requests get five options, 98.7% at least one; 21% of the drawn pictures pass the rules.

## Limits

- Flats with 4 or more bedrooms are rare in the training data (616 with 4, 192 with 5+) and fail more often: 75% of 4-bedroom and one in three 5-bedroom requests get five options.
- On its own, fewer than half of the raw pictures have the right number of bedrooms. Use it with rules that check the result, and draw several pictures per request.
- Tested on outlines traced from ResPlan, not on photos of real hand sketches.
- Trained on listings from one dataset: the layouts follow its conventions, not every building code or culture.
- The score in the app ranks the options of one request; it has not been compared with the judgement of architects.

## How to use

```python
import json
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

repo = "iaac-maai/hackathon-team4-layout-cvae"
session = ort.InferenceSession(hf_hub_download(repo, "layout_decoder.onnx"))
config = json.load(open(hf_hub_download(repo, "layout_cvae_config.json")))

# a 80 m² flat with 2 bedrooms and a balcony, as a simple rectangle
silhouette = np.zeros((128, 128), np.float32)
silhouette[30:98, 15:113] = 1
area = (np.log(80) - config["condition"]["area_mean"]) / config["condition"]["area_std"]
brief = np.array([0, 1, 0, 0, 0, 1, area], np.float32)          # bedrooms one-hot (1..5+), balcony, area

n = 5
maps = session.run(None, {
    "z": np.random.default_rng(0).standard_normal((n, 32)).astype(np.float32),
    "s": np.repeat(silhouette[None, None], n, axis=0),
    "c": np.repeat(brief[None], n, axis=0),
})[0]                                                            # n × 8 × 128 × 128
rooms = maps[:, :5].argmax(1)                                    # 0 living, 1 bedroom, 2 bathroom, 3 kitchen, 4 balcony
```

To turn the maps into plans with walls, doors, windows and a DXF file, use `layout_core.py` and `service.py` from [`02_server/`](https://github.com/iaac-maai/hackathon-team4-resplan/tree/main/02_server).

## Files

| File | |
|---|---|
| `layout_decoder.onnx` | the decoder (9.3 MB) |
| `layout_cvae_config.json` | inputs, preprocessing, training settings and the validation checks |
| `room_rules.json` | which rooms open to which, measured on 3,000 ResPlan plans (used by the rules) |

## Licence

Model and code: MIT. Training data: ResPlan, CC BY 4.0.
