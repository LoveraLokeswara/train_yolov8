# SYDE 770 PA3 - YOLOv8 Training Bundle

- fine-tune a **pretrained YOLOv8** detector
- train on your custom dataset
- keep the assignment class IDs exactly:
  - `0: timmies`
  - `1: cup`
- log experiments with **TensorBoard** by default, with optional **W&B**, **MLflow**, or **ClearML**

## Files

- `train_yolov8.py` - main training script
- `data_syde770_example.yaml` - example dataset YAML with the correct class names
- `configs/baseline.yaml` - a solid first run
- `configs/refined.yaml` - a second run with a different optimization/augmentation setup
- `requirements.txt` - Python packages

## 1) Install

Create a virtual environment first, then install PyTorch for your CUDA version from the official PyTorch site.

After that, install the rest:

```bash
pip install -r requirements.txt
```

## 2) Put your dataset in YOLO detection format

Expected structure:

```text
your_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/          # optional
├── labels/
│   ├── train/
│   ├── val/
│   └── test/          # optional
└── timmies_data.yaml
```

Each label file should be YOLO detection format:

```text
class_id x_center y_center width height
```

All box coordinates must be normalized to `[0, 1]`.

## 3) Edit your dataset YAML

Use `data_syde770_example.yaml` as the template and point it to your dataset root.

Important: the class names must stay exactly:

```yaml
names:
  0: timmies
  1: cup
```

The script will check this automatically.

## 4) Test the script locally before booking GPU time

This just validates your dataset YAML and prints the resolved settings:

```bash
python train_yolov8.py \
  --data /absolute/path/to/timmies_data.yaml \
  --config configs/baseline.yaml \
  --dry-run
```

## 5) Run training

### Baseline run

```bash
python train_yolov8.py \
  --data /absolute/path/to/timmies_data.yaml \
  --config configs/baseline.yaml \
  --device 0 \
  --name baseline_tb \
  --tensorboard
```

### Refined run

```bash
python train_yolov8.py \
  --data /absolute/path/to/timmies_data.yaml \
  --config configs/refined.yaml \
  --device 0 \
  --name refined_tb \
  --tensorboard
```

If you want a smaller model for limited VRAM:

```bash
python train_yolov8.py \
  --data /absolute/path/to/timmies_data.yaml \
  --model yolov8n.pt \
  --config configs/baseline.yaml \
  --device 0 \
  --name baseline_n
```

## 6) Resume an interrupted run

```bash
python train_yolov8.py \
  --data /absolute/path/to/timmies_data.yaml \
  --resume runs/syde770_pa3/baseline_tb/weights/last.pt
```

## 7) Experiment tracking

### TensorBoard (default in this bundle)

Training will save logs under your run directory. Launch TensorBoard with:

```bash
tensorboard --logdir runs/syde770_pa3
```

### Weights & Biases

Install/login once:

```bash
wandb login
```

Then run:

```bash
python train_yolov8.py \
  --data /absolute/path/to/timmies_data.yaml \
  --config configs/baseline.yaml \
  --device 0 \
  --name baseline_wandb \
  --wandb
```

### MLflow

Start a local MLflow server:

```bash
mlflow server --backend-store-uri runs/mlflow
```

Then run:

```bash
python train_yolov8.py \
  --data /absolute/path/to/timmies_data.yaml \
  --config configs/baseline.yaml \
  --device 0 \
  --name baseline_mlflow \
  --mlflow \
  --mlflow-uri runs/mlflow \
  --mlflow-experiment syde770_pa3
```

### ClearML

Initialize once:

```bash
clearml-init
```

Then train with:

```bash
python train_yolov8.py \
  --data /absolute/path/to/timmies_data.yaml \
  --config configs/baseline.yaml \
  --device 0 \
  --name baseline_clearml \
  --clearml
```

## 8) What the script saves

Inside each run directory you should get:

- `weights/best.pt`
- `weights/last.pt`
- plots such as loss curves, PR curves, confusion matrix, and sample predictions
- `run_summary.json`
- `effective_train_args.yaml`
- `merged_script_config.json`

Those files are useful for your report and for reproducing runs.

## Notes

- The script defaults to `yolov8s.pt`, which is a reasonable middle ground. `yolov8n.pt` is lighter if VRAM is tight.
- The final validation step is enabled by default. Use `--no-final-val` if you want to skip it.
- If your dataset YAML already points to a `test` split, you can evaluate on it with:
  ```bash
  --eval-split test
  ```
