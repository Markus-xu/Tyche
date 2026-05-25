# Tyche

This is the organized core code directory for Tyche. It contains data loading, model architecture, generative training components, base training, curriculum fine-tuning, and inference scripts. The recommended working directory is:


## Directory Layout

```text
Tyche_code/
├── train.py                         # Base one-step training entry point
├── inference.py                     # Streaming multi-IC, multi-ensemble inference with 6/24h-step outputs
├── inference_typhoon.py             # Typhoon case-study inference script
├── dataloader_api/
│   ├── dataloader.py                # HDF5 data loading, normalization, training sample construction
│   └── __init__.py
├── generating/
│   ├── loss.py                      # EDM / TrigFlow / SCM / MeanFlow losses
│   ├── precond.py                   # EDMPrecond / PassPrecond / MeanFlowPrecond
│   ├── sampler.py                   # Inference samplers and solvers
│   └── __init__.py
├── models/
│   ├── tyche.py                     # Main Tyche model
│   ├── layers.py                    # Attention, RoPE, AttenBlock, SwinTransformer, etc.
│   ├── utils.py                     # Shape2D, window partition/reverse, timestep embedding
│   └── __init__.py
└── finetuning/
    ├── curriculum_finetune.py       # MeanFlow multi-step curriculum fine-tuning
    └── __init__.py
```


## Data Convention

Default paths are relative to `Tyche_code`:

```text
./data/train/*.h5
./data/valid/*.h5
./data/test/*.h5
./data/mean.npy
./data/std.npy
```

The HDF5 files are expected to contain a `fields` dataset. The code currently crops data to `:120, :240` and uses 69 weather-variable channels:

```text
0-12   z0-z12
13-25  q0-q12
26-38  t0-t12
39-51  U0-U12
52-64  V0-V12
65     u10
66     v10
67     t2m
68     msl
```

`DataLoaderParams` enables z-score normalization by default. The default statistics files are `./data/mean.npy` and `./data/std.npy`.

## Model

Main model import:

```python
from models import Tyche
```

Default configuration:

```text
img_resolution = (120, 240)
in_channels    = 69
out_channels   = 69
window_size    = (10, 10)
shift_size     = (5, 5)
patch_size     = (2, 2)
depth          = 12
dim            = 1024
heads          = 12
```

`Tyche` forward interface:

```python
out = model(x, t, y, r=None, jvp=False, return_logvar=False)
```

Here, `x` is the noisy/generated state, `y` is the conditioning field, `t` is the current time or noise time, and `r` is used by MeanFlow.

## Base Training

`train.py` is the base one-step training entry point. By default, it trains `tyche + MeanFlow`:

```bash
python train.py \
  --selected-model tyche \
  --selected-precond MeanFlow \
  --train-data-path ./data/train \
  --valid-data-path ./data/valid \
  --checkpoint-dir ./checkpoints \
  --log-dir ./logs \
  --epochs 500 \
  --batch-size 1
```

Supported preconditioner/loss combinations:

```text
MeanFlow -> MeanFlowPrecond + MeanFlowLoss
EDM      -> EDMPrecond + EDMLoss
Trig     -> PassPrecond + TrigFlowLoss
SCM      -> PassPrecond + SCMLoss
```



Training checkpoints are saved as plain `state_dict` files:

```text
./checkpoints/{run_name}_best.pth
```

This format can be loaded directly by the current `inference.py` through `model.load_state_dict(...)`.

## Multi-Step Fine-Tuning

`finetuning/curriculum_meanflow.py` performs MeanFlow multi-step curriculum fine-tuning. The default schedule is:

```text
stage_steps       = 1,2
epochs_per_stage = 20,20
```

Example:

```bash
python finetuning/curriculum_meanflow.py \
  --pretrained-path ./checkpoints/best_model.pth \
  --train-data-path ./data/train \
  --valid-data-path ./data/valid \
  --test-data-path ./data/test \
  --checkpoint-dir ./checkpoints \
  --log-dir ./logs
```

This script only supports `MeanFlow`. It uses ensemble rollout and CRPS loss, and is intended for multi-step autoregressive fine-tuning from a base checkpoint.

## Inference

### Multi-Initial-Condition Ensemble Inference

`inference.py` reads `./data/test/2020.h5` by default and loads `./checkpoints/best_model.pth`:

```bash
python inference.py \
  --checkpoint-path ./checkpoints/best_model.pth \
  --test-file ./data/test/2020.h5 \
  --results-dir ./results \
  --selected-precond MeanFlow \
  --num-steps 1 \
  --num-ensemble 20 \
  --n-iter 60 \
  --max-initial-conditions 50 \
  --ic-batch-size 4
```

The output is an HDF5 file containing:

```text
start_indices
save_step_indices
inputs
true
predicted
predicted_mean
```

The current saving policy starts at forecast step 4 and saves every 4 forecast steps, corresponding to 24-hour intervals.

### Typhoon Case Inference

`inference_typhoon.py` is for typhoon case studies. It includes `date_to_index(...)`, which converts year/month/day/hour into a 6-hourly data index. The script currently uses a fixed `./checkpoints/best_model.pth` loading path in parts of the code; this can be parameterized if needed.
