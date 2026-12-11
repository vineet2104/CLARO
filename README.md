# CLARO: Clutter Aware Robot Orchestrator for Open-Vocabulary Grasping using VLM Agents (WACV 2027)

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://claro-grasp.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2610.24016-b31b1b.svg)](https://arxiv.org/abs/2610.24016)

**CLARO** is a training-free VLM agent that retrieves a named object from clutter by calling perception and manipulation tools (`survey_scene`, `locate_object`, `grasp`, `push`) in a closed loop with memory. This repository also provides our benchmark for evaluating VLM-driven robotic grasping in cluttered tabletop scenes: a UR5 robot with a Robotiq 2F-140 gripper must retrieve a named target object from a cluttered pile and place it in a basket, simulated in PyBullet with photorealistic Blender EEVEE rendering.

The benchmark includes **CLARO** and **4 integrated baselines**, all evaluated under identical conditions (same scenes, budget, camera, and success criterion). Please refer to the paper for detailed results and analysis.

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Usage](#usage)
   - [Methods](#methods)
   - [VLM API Configuration](#vlm-api-configuration)
   - [Configuration](#configuration)
   - [Outputs](#outputs)
4. [Reproducing the Paper](#reproducing-the-paper)
   - [Benchmark Protocol](#benchmark-protocol)
   - [Reproducibility](#reproducibility)
5. [Citation](#citation)

---

## Installation

### 1. Conda Environment

```bash
conda create -n claro python=3.9 -y
conda activate claro
```

The CUDA extensions (PointNet2, GraspNet, GroundingDINO, Detectron2) are compiled against PyTorch's CUDA 12.1. If the system CUDA toolkit (`nvcc --version`) is not 12.1, install CUDA 12.1 into the conda environment:

```bash
conda install -c nvidia/label/cuda-12.1.0 cuda -y
```

Set these variables in every new shell before building or running:

```bash
export CUDA_HOME=$CONDA_PREFIX
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

CUDA 12.1 does not accept gcc newer than 12. If `gcc --version` is 13 or newer, install gcc 12 in the environment and point the builds at it:

```bash
conda install -c conda-forge gxx_linux-64=12 -y

export CC=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-gcc
export CXX=$CONDA_PREFIX/bin/x86_64-conda-linux-gnu-g++
export NVCC_PREPEND_FLAGS="-ccbin $CXX"
```

```bash
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121

pip install torch-scatter==2.1.2 torch-cluster==1.6.3 \
    -f https://data.pyg.org/whl/torch-2.3.1+cu121.html

pip install -r requirements.txt

pip install flash_attn==2.7.4.post1 --no-build-isolation
pip install git+https://github.com/IDEA-Research/GroundingDINO.git@856dde20aee659246248e20734ef9ba5214f5e44
pip install 'git+https://github.com/facebookresearch/detectron2.git'
pip install git+https://github.com/openai/CLIP.git
```

### 2. GraspGen

```bash
cd third_party/pointnet2_ops && pip install . && cd ../..
cd third_party/graspgen && pip install -e . && cd ../..
```

### 3. GraspNet (ThinkGrasp, UnoGrasp, CLARO `--ablation graspnet`)

```bash
export SKLEARN_ALLOW_DEPRECATED_SKLEARN_PACKAGE_INSTALL=True
pip install graspnetAPI==1.2.10

cd third_party/graspnet/pointnet2
python setup.py install
cd ../knn
python setup.py install
cd ../../..
```

`graspnetAPI` upgrades NumPy. The code requires NumPy 1.26.4, so re-pin it after this step:

```bash
pip install numpy==1.26.4
```

### 4. Blender (headless rendering)

Blender >= 4.4 required for EEVEE rendering:

```bash
wget https://download.blender.org/release/Blender5.1/blender-5.1.0-linux-x64.tar.xz
tar -xf blender-5.1.0-linux-x64.tar.xz -C /opt/
ln -s /opt/blender-5.1.0-linux-x64 /opt/blender

export BLENDER=/opt/blender/blender
export PATH=/opt/blender:$PATH

# Virtual display (required for headless servers)
Xvfb :100 -screen 0 1920x1080x24 &
export DISPLAY=:100
```

Use `--renderer pybullet` to skip Blender during debugging.

### 5. Assets and Checkpoints (not in git)

| Path | Contents | Needed by | Source |
|------|----------|-----------|--------|
| `owg_robot/assets/unified_objects/` | Object meshes + URDFs (~12 GB) | all methods | Contact the authors |
| `owg_robot/assets/dtc_objects/` | DTC objects (~21 GB) | all methods | Contact the authors |
| `third_party/sam3/` | SAM3 repo files, including `sam3.pt` | CLARO, OWG, GraspMAS, UnoGrasp | [facebook/sam3](https://huggingface.co/facebook/sam3) — gated, accept the licence and run `hf auth login` |
| `checkpoints/graspgen/` | `graspgen_robotiq_2f_140.yml` + `_gen.pth` + `_dis.pth` | CLARO | [GraspGen checkpoints](https://github.com/NVlabs/GraspGen#download-checkpoints) |
| `checkpoints/unograsp/UnoGrasp-Ratio-RL-IoU-nlp-small/` | Finetuned Qwen2.5-VL | UnoGrasp | [FBK-TeV/UnoGrasp-Ratio-RL-IoU-nlp-small](https://huggingface.co/FBK-TeV/UnoGrasp-Ratio-RL-IoU-nlp-small) |
| `~/.cache/torch/hub/checkpoints/sam_vit_h_4b8939.pth` | SAM ViT-H for LangSAM | ThinkGrasp | [sam_vit_h_4b8939.pth](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth) |
| `graspmas/weights/swinbase_part_0a0000.pth` | VLPart SwinBase | GraspMAS | [segment-anything-and-name-it v1.0](https://github.com/Cheems-Seminar/segment-anything-and-name-it/releases/download/v1.0/swinbase_part_0a0000.pth) |
| `graspmas/weights/RAGT-3-3.pth` | RAGT grasp model | GraspMAS | Google Drive file `1dVHA0ZG7ATv4GGDYikTmSonZGbCY16ml`, via `gdown` |

Downloads, from the repository root:

```bash
# SAM3 (CLARO, OWG, GraspMAS, UnoGrasp) — needs `hf auth login`
hf download facebook/sam3 --local-dir third_party/sam3

# GraspGen (CLARO) — only the Robotiq 2F-140 files are needed
hf download adithyamurali/GraspGenModels --include "*graspgen_robotiq_2f_140*" \
    --local-dir GraspGenModels
mkdir -p checkpoints/graspgen
find GraspGenModels -path "*/.cache/*" -prune -o \
    -type f -name "graspgen_robotiq_2f_140*" -exec cp {} checkpoints/graspgen/ \;

# UnoGrasp
hf download FBK-TeV/UnoGrasp-Ratio-RL-IoU-nlp-small \
    --local-dir checkpoints/unograsp/UnoGrasp-Ratio-RL-IoU-nlp-small

# ThinkGrasp (LangSAM)
mkdir -p ~/.cache/torch/hub/checkpoints
wget -P ~/.cache/torch/hub/checkpoints \
    https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth

# GraspMAS
pip install gdown
cd graspmas/weights
wget https://github.com/Cheems-Seminar/segment-anything-and-name-it/releases/download/v1.0/swinbase_part_0a0000.pth
gdown 1dVHA0ZG7ATv4GGDYikTmSonZGbCY16ml
cd ../..
```

Contact the authors for the object assets.
---

## Quick Start

```bash
# 1. Activate environment
conda activate claro

# 2. Set API keys (create .env in repo root — auto-loaded at startup)
echo 'NV_API_KEY=...' >> .env        # Required: NVIDIA API gateway (Gemini + GPT)
echo 'OPENAI_API_KEY=...' >> .env    # Required for OWG/ThinkGrasp/GraspMAS

# 3. Single episode (debug)
python demo.py --method claro --n_episodes 1 --seed 42 --renderer pybullet

# 4. Full benchmark (100 episodes, parallel)
python demo_parallel.py --method claro --n_episodes 100 --seed 100 \
    --n_workers 4 --n_gpus 2 --lighting_mode easy \
    --output_dir rollouts/claro_seed100_easy
```
---

## Usage

### Methods

| Method | `--method` | VLM | Grasping | Grounding |
|--------|-----------|-----|----------|-----------|
| **CLARO** | `claro` | Gemini 3.1 Pro | 6-DOF GraspGen | VLM pointer + SAM3 |
| **OWG** | `owg` | GPT-5.4 | 4-DOF GR-ConvNet | SAM3 auto-masks |
| **ThinkGrasp** | `thinkgrasp` | GPT-5.4 | 6-DOF GraspNet | LangSAM |
| **GraspMAS** | `graspmas` | GPT-5.4 | 6-DOF RAGT | VLPart + SAM |
| **UnoGrasp** | `unograsp` | Qwen2.5-VL (finetuned) | 6-DOF GraspNet | UnoGrasp VLM |

All methods share the same environment, camera, 10-action budget, and success check.

### VLM API Configuration

By default, CLARO calls **Gemini 3.1 Pro** through the **NVIDIA API gateway** (`NV_API_KEY`). The model name `gcp/google/gemini-3.1-pro-preview` routes through NVIDIA's inference endpoint, not Google's API directly.

If you prefer to use the **Google Gemini API directly**, change the model name to the `gemini-` prefix format:

```bash
# Via NVIDIA gateway (default) — requires NV_API_KEY
python demo.py --method claro --model_name "gcp/google/gemini-3.1-pro-preview" ...

# Via Google API directly — requires GOOGLE_API_KEY
python demo.py --method claro --model_name "gemini-2.5-pro" ...
```

The routing logic in `models.py` dispatches based on model name prefix:

| Prefix | API | Key Required |
|--------|-----|--------------|
| `gcp/*`, `nvidia/*`, `openai/*`, `aws/*` | NVIDIA gateway | `NV_API_KEY` |
| `gemini-*` | Google Gemini API | `GOOGLE_API_KEY` |
| `gpt-*`, `o1-*`, `o3-*` | OpenAI direct | `OPENAI_API_KEY` |

### Configuration

All fairness-critical settings are in **`config/benchmark.yaml`** — the single source of truth.

#### Key Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--method` | `claro` | `claro` / `owg` / `thinkgrasp` / `graspmas` / `unograsp` |
| `--n_episodes` | 50 | Number of episodes |
| `--seed` | random | Master seed for reproducibility |
| `--lighting_mode` | `easy` | `easy` (matched lighting) / `hard` (random HDRI) |
| `--clutter_level` | `high` | `low` / `medium` / `high` spawn density |
| `--max_actions` | 10 | Manipulation budget per episode |
| `--model_name` | Gemini 3.1 Pro | Override VLM for any method |
| `--ablation` | — | CLARO ablation: `no_push` / `no_memory` / `no_feedback` / `graspnet` / `gpt5` |

#### Clutter Categorization

Clutter difficulty is categorized **post-hoc** from measured target occlusion after the scene settles, not from the spawn preset:

- **Low**: target occlusion ≤ 60%
- **High**: target occlusion > 60%

Adjustable with `--occlusion_threshold`.

### Outputs

Each run produces a directory with per-episode data:

```
rollouts/{method}_{timestamp}/
├── run_config.json           # Full experiment config
├── results.jsonl             # One JSON record per episode
├── summary.json              # Aggregate metrics
└── ep_000_grasp_{object}/
    ├── *_task.json           # Episode metadata
    ├── *_log.log             # Execution log
    ├── *_video.mp4           # Blender-rendered video
    └── vlm_steps/            # Per-step VLM I/O (images + responses)
```

#### Offline Video Rendering

```bash
python scripts/render_blend_to_mp4.py rollouts/claro_*/
# Camera presets: thirdperson (default), topdown, side
```
---

## Reproducing the Paper

### Benchmark Protocol

The paper reports results over **100 episodes × 2 lighting modes × 3 seeds** per method.

To reproduce the full benchmark for one method:

```bash
# Easy lighting — 3 seeds
python demo_parallel.py --method claro --n_episodes 100 --seed 100 \
    --lighting_mode easy --n_workers 4 --n_gpus 2 \
    --output_dir rollouts/claro_easy_seed100

python demo_parallel.py --method claro --n_episodes 100 --seed 200 \
    --lighting_mode easy --n_workers 4 --n_gpus 2 \
    --output_dir rollouts/claro_easy_seed200

python demo_parallel.py --method claro --n_episodes 100 --seed 300 \
    --lighting_mode easy --n_workers 4 --n_gpus 2 \
    --output_dir rollouts/claro_easy_seed300

# Hard lighting — 3 seeds
python demo_parallel.py --method claro --n_episodes 100 --seed 100 \
    --lighting_mode hard --n_workers 4 --n_gpus 2 \
    --output_dir rollouts/claro_hard_seed100

python demo_parallel.py --method claro --n_episodes 100 --seed 200 \
    --lighting_mode hard --n_workers 4 --n_gpus 2 \
    --output_dir rollouts/claro_hard_seed200

python demo_parallel.py --method claro --n_episodes 100 --seed 300 \
    --lighting_mode hard --n_workers 4 --n_gpus 2 \
    --output_dir rollouts/claro_hard_seed300
```

Replace `--method claro` with any other method name. Same seeds produce identical scenes across methods.

### Reproducibility

- **Deterministic scenes:** Episode seed = `base_seed + 1000 × episode_index`
- **Worker recycling:** `--max_eps_per_subprocess 15` prevents PyBullet memory leaks
- **Same seed → same scenes** across methods and runs
---

## Citation

If you use this code or benchmark, please cite:

```bibtex
@inproceedings{kim2027claro,
  title     = {{CLARO}: Clutter Aware Robot Orchestrator for Open-Vocabulary Grasping using {VLM} Agents},
  author    = {Kim, Sungsu and Bhat, Vineet and Krishnamurthy, Prashanth and Karri, Ramesh and Khorrami, Farshad},
  booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027}
}
```
