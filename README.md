<h1 align="center">Sketcheat</h1>

<p align="center">
Team 4: from a sketch of a flat's outline to five floor plans<br>
Daria Basha, Fawad Saleem, Hetashri Kalyani, Luis Wulf<br>
AI Methods I, hackathon, IAAC MaAI 2026/27 (16 to 20 November 2026)
</p>

<p align="center">
<a href="01_autoencoder/"><img alt="Trained with PyTorch" src="https://img.shields.io/badge/trained_with-PyTorch-1b2129?style=flat-square&logo=pytorch&logoColor=white"></a>
<a href="02_server/"><img alt="Served with ONNX Runtime" src="https://img.shields.io/badge/served_with-ONNX_Runtime-1b2129?style=flat-square&logo=onnx&logoColor=white"></a>
<a href="https://team4-layout-server.onrender.com"><img alt="Layout server on Render" src="https://img.shields.io/badge/server-Render-1b2129?style=flat-square&logo=render&logoColor=white"></a>
<a href="03_app/"><img alt="App on Cloudflare Pages with D1" src="https://img.shields.io/badge/app-Cloudflare_Pages_+_D1-1b2129?style=flat-square&logo=cloudflare&logoColor=white"></a>
<a href="03_app/"><img alt="Accounts with Supabase Auth" src="https://img.shields.io/badge/accounts-Supabase_Auth-1b2129?style=flat-square&logo=supabase&logoColor=white"></a>
</p>

An architect at the start of a design has the outline of a flat and a brief: so many square metres, so many bedrooms, a balcony or not. Draw the outline on paper, take a photo, type the brief, and Sketcheat answers with five different floor plans that fit the outline, with rooms, walls, doors and windows in metres, ranked by a score, each one ready to open in CAD as a DXF.

**[Open the app](https://sketcheat-team4.pages.dev)** · [layout server](https://team4-layout-server.onrender.com) · [the layout model on Hugging Face](https://huggingface.co/iaac-maai/hackathon-team4-layout-cvae) · [Monday's model](https://huggingface.co/iaac-maai/hackathon-team4-resplan-ae) · [final hand-in](04_final/)

![The app in five steps: the photo of an outline becomes the model's input, the model draws 30 layouts and the rules keep the 5 best, you swipe through them, each option shows its score and how the rooms connect, and the saved layouts wait in your gallery with their DXF](docs/images/app_tour.gif)

## The idea

The model invents the zoning, and written rules turn it into a clean plan. A conditional VAE, trained on 15,832 flats of ResPlan, has learned where living rooms, bedrooms, bathrooms, kitchens and balconies usually go inside an outline. Give it the outline, the area, the number of bedrooms and the balcony, and every set of 32 random numbers gives another layout. The rules of step 3 straighten the rooms, add walls, doors and windows, drop the layouts that break them (a bedroom under 9 m², no door to the bathroom, the wrong number of bedrooms…) and keep the five best that differ from each other.

![From the model's raw picture to a clean plan, stage by stage](01_autoencoder/figures/50_step3_stages.png)

From the model's raw picture to the plan the rules make of it. The whole pipeline, step by step, is in [`PIPELINE.md`](PIPELINE.md).

## The model

```mermaid
flowchart LR
  P["Training target<br/>8 room maps, 128 × 128"] --> E["Encoder<br/>(training only)"]
  S["Silhouette<br/>128 × 128"] --> E
  C["Condition: bedrooms 1–5+,<br/>balcony, log area"] --> E
  E --> Z["32 numbers z"]
  Z --> D["Decoder (ONNX in the app)<br/>sees the silhouette at 8–128 px"]
  S --> D
  C --> D
  D --> M["8 maps: living, bedroom, bathroom,<br/>kitchen, balcony, wall, door, window"]
  M --> R["Step 3: rules, walls, doors,<br/>score, 5 best → DXF"]
  classDef model fill:#EEEDFE,stroke:#7F77DD,color:#26215C
  classDef rule fill:#E1F5EE,stroke:#1D9E75,color:#04342C
  class E,Z,D model
  class R rule
```

In the app only the decoder runs: z is drawn at random, 30 times per request. Two versions of the layout model, on the same data and the same split (12,682 train, 1,580 validation, 1,570 test plans), with the same loss (binary cross-entropy + Dice + β · KL, β = 0.008):

| Network | What changed | Trained | On the same validation requests |
|---|---|---|---|
| v1 | conditional VAE | laptop CPU, 28 epochs (best 20), 68 min | bedrooms right in 35% of the raw pictures, 7.8 usable pictures of 30, 5 options for 85% of requests |
| **v2 (in the app)** | the condition reaches every decoder layer (FiLM), wider decoder at 8–32 px | Colab GPU, 51 epochs (best 36) | bedrooms right in 46%, 9.25 usable of 30, 5 options for 92.5% of requests |

![Monday's three CVAEs and the layout model v1 against v2](01_autoencoder/figures/73_setups_compared.png)

Left: Monday's CVAE in three sizes on the same split; z64 has the lowest test objective, and the bigger z128 does not help. Right: v1 against v2 on the same validation requests, and v2 on the test outlines below. v2 gets the number of bedrooms right more often, so more pictures survive the rules and more requests get five options.

![Training of the layout model v2, the one in the app](01_autoencoder/figures/74_v2_training.png)

The training of **v2**, the model in the app (51 epochs on a Colab GPU, best epoch 36), on the validation plans. From left to right: the rebuilding error (binary cross-entropy and Dice, lower is better), the KL term (how much information the latent code carries), how often the generated picture has the number of bedrooms and the balcony that were asked for (the dashed line is v1), and the score used to choose the best epoch (red line). The chart and the per-epoch log, with the training loss of every epoch, were saved by the Colab run: [`01_autoencoder/results/layout_cvae_v2_training.json`](01_autoencoder/results/layout_cvae_v2_training.json). The run's settings and validation checks are in [`02_server/model/layout_cvae_config.json`](02_server/model/layout_cvae_config.json).

![Training and validation loss of the layout model v1](01_autoencoder/figures/42_cvae_training.png)

The training curve of **v1**, the baseline ([`04_layout_generator.ipynb`](01_autoencoder/notebook/04_layout_generator.ipynb)). Which notebook makes which model is listed in [`01_autoencoder/`](01_autoencoder/README.md#which-notebook-makes-which-model).

## How good the layouts are

We ran the model the app uses (the ONNX file on the server, the same rules, the same 30 pictures per round) on **300 outlines of the test split**, plans never used for training or for choosing the epoch. Each request asks for what the real flat has: its outline, area, bedrooms and balcony ([`09_test_outlines.ipynb`](01_autoencoder/notebook/09_test_outlines.ipynb), results in [`01_autoencoder/results/`](01_autoencoder/results/)).

| 300 test outlines | v2 in the app |
|---|---|
| requests with 5 options | **91%** (validation: 92.5%) |
| requests with at least one option | 98.7% |
| requests with no option | 4 (1.3%) |
| drawn pictures that pass the rules | 21% |
| requests that need a second round of 30 pictures | 26% |
| score of the best option, median | 0.92 |
| time per request on a laptop CPU | about 2 s |

![Results on the test outlines by number of bedrooms](01_autoencoder/figures/70_test_outlines.png)

With 1 to 3 bedrooms, about 92% of the requests get five options. With 4 bedrooms it drops to 75% and with 5 to one request of three, and only 10% and 6% of their pictures pass the rules: the training data has few such flats (616 with 4 bedrooms, 192 with 5 or more), and big flats are where the model merges bedrooms. The best option of almost every request scores between 0.85 and 0.96, so the score ranks the options of one request but barely separates a good plan from an acceptable one.

![Why pictures are dropped](01_autoencoder/figures/71_test_drop_reasons.png)

Most pictures are dropped for their shape rather than their zoning: bedrooms and balconies with too many corners, living rooms and kitchens narrower than 1.6 m, bedrooms that are too small. Rooms that are drawn but not connected ("no door to …") come next. These are the places where the model, or the step that straightens its picture, still needs work.

![Three test plans with the model's best option, and three requests that failed](01_autoencoder/figures/72_test_examples.png)

Top two rows: real test plans next to the model's best option for the same outline and the same brief. The model does not copy the real plan; it finds another plausible zoning, with the living room in the middle and the bedrooms on the outside walls. Bottom row: the requests that got no option. They are the extreme outlines: a 340 m² flat with 4 bedrooms and a jagged outline, where the rooms come out with too many corners; a long, narrow 66 m² flat where two bedrooms do not fit; two very small flats (34 and 42 m², 1 bedroom) where the balcony, the bedroom or the bathroom come out too small. These are the cases to fix next, in the model or in the rules.

The score ranks the options (room sizes, doors, windows, rectangular rooms); it is not a check against building rules, accessibility or comfort. No architect has rated the options yet.

## The app

Take or upload a photo of the outline (if no closed shape is found, tap the corners), type the area, bedrooms and balcony, and wait about a minute while the free server wakes up. Then swipe: right saves a layout to your gallery, left skips it. In the gallery you can stretch rooms or swap their uses and download the DXF. Details in [`03_app/`](03_app/).

**Your own account.** Sign up with an email and a password (Supabase Auth keeps the accounts and the password hashes). Every request and every saved layout carries your user id, taken from the session and never from the browser, so nobody else sees your sketches or your plans. The [privacy page](https://sketcheat-team4.pages.dev/privacy) is open to everyone; a test account is in the course hand-in, never in this repository.

## How it works

```mermaid
flowchart LR
  U["Architect<br/>phone or laptop"] -->|"HTTPS"| P["Page<br/>Cloudflare Pages"]
  P -->|"/api/* with the login cookie"| W["Pages Functions<br/>login check, API"]
  W -->|"who is this?"| S["Supabase Auth<br/>accounts"]
  W -->|"/health · /api/design"| R["Layout server on Render<br/>ONNX decoder + rules"]
  W -->|"SQL, WHERE user_id = ?"| D[("D1<br/>designs · saved_layouts")]
  classDef you fill:#fbe9e4,stroke:#c93b1b,color:#3d120a
  classDef part fill:#ffffff,stroke:#1b2129,color:#1b2129
  classDef store fill:#f4f5f6,stroke:#1b2129,color:#1b2129
  class U you
  class P,W,R part
  class S,D store
```

The page never talks to the model or the database: the Functions check the session with Supabase, ask the layout server, and keep every request and saved layout in D1. If the server sleeps, the page says so and tries again; if many people ask at once, the server answers "busy" and the page waits in line. Every arrow is mapped to the code in [`04_final/diagrams/1_system.md`](04_final/diagrams/1_system.md).

## Live parts

| Part | Link | Day |
|---|---|---|
| The layout model of the app (LayoutCVAE v2, ONNX) on Hugging Face | https://huggingface.co/iaac-maai/hackathon-team4-layout-cvae | Thursday, published after the review |
| Monday's model (CVAE, VAE blend) on Hugging Face | https://huggingface.co/iaac-maai/hackathon-team4-resplan-ae | Monday |
| Layout server: our layout model (Starlette, ONNX Runtime) | https://team4-layout-server.onrender.com | Tuesday |
| Search server: ResPlan plans by bedrooms and area (Gradio) | https://team4-resplan-server.onrender.com | Tuesday |
| App: page, API, D1 | https://sketcheat-team4.pages.dev | Wednesday |
| Accounts (Supabase Auth), privacy page | the same app | Thursday |

The free Render servers sleep after 15 minutes without requests; the first call then takes about a minute.

## Repository

| Folder | What's in it |
|---|---|
| [`01_autoencoder/`](01_autoencoder/) | Monday: the CVAE in three sizes and the VAE blend, the class autoencoder for search and anomalies. Tuesday to Thursday: the layout model v1 and v2, step 3 (the rules) and step 4 (photo → silhouette). After the review: the test on test outlines. Figures, results, and which notebook makes which model |
| [`02_server/`](02_server/) | the layout server on Render: the API, the ONNX decoder in `model/`, `layout_core.py` and a notebook that calls it |
| [`02_model_server/`](02_model_server/) | the search server on Render (Gradio): bedrooms and area in, six matching ResPlan plans with their scores out |
| [`03_app/`](03_app/) | the app on Cloudflare: the page, the Functions, the D1 schema; our Wednesday user stories and diagrams in `03_app/diagrams/` |
| [`04_final/`](04_final/) | the final hand-in: our three statements, the limitations, the three diagrams of the final app and the proofs |
| [`docs/images/`](docs/images/) | the animation at the top, made from screenshots of the app and figure 62 |
| [`impulse/`](impulse/) | our impulse talk on generative AI |
| [`PIPELINE.md`](PIPELINE.md) | how a sketch becomes five plans, step by step, with the technical details |

## Dataset and licence

[ResPlan](https://github.com/dariabasha/ResPlan): 17,000 residential floor plans from public real-estate listings, as vector geometry with room graphs (we use the copy in Daria's fork; the original is on [Kaggle](https://www.kaggle.com/datasets/resplan/resplan)). Data CC BY 4.0, code MIT. The data isn't in this repository: put `ResPlan.pkl` and `split.json` in `data/`.

Our code is MIT, see [LICENSE](LICENSE).

## AI usage

| | |
|---|---|
| **Tools** | ChatGPT, Claude, Claude Code (agent), GitHub Copilot coding agent |
| **Why** | to understand the CVAE workflow and a dataset that was new to us, to write and debug code faster, and for first drafts of the texts |
| **Where** | Monday: Claude made the empty repository structure (folders, `.gitignore`, `LICENSE`, README template); ChatGPT helped with the assignment, the dataset, autoencoder concepts and the CVAE code. Tuesday to Thursday: implementation questions, debugging, model evaluation, reading the results and the documentation. After the review: the Copilot coding agent drafted the hand-in texts and the clean-up (pull request #3); Claude Code wrote the test notebook `09_test_outlines.ipynb`, the animation at the top, this README and a draft of the three statements, which we checked and rewrote |
| **How** | suggested code and texts were reviewed and adapted, never taken as correct by themselves. We checked them against the code, the notebook outputs and the assignment: tensor sizes, the validation checks every epoch, our own sketches in the app, `/api/saved` without a session (401), and every number in the texts against the notebook that made it |

**Lessons learned:** the model alone was not enough. Its raw pictures get the number of bedrooms right less than half of the time; the rules and a test on outlines the model never saw told us more than the loss curve. AI drafts of documentation need the same checking as AI code: a diagram can describe the system that was planned, not the one that was built.
