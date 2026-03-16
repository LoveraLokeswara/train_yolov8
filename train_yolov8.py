#!/usr/bin/env python3
"""
Typical usage
-------------
python train_yolov8.py \
    --data data/timmies_data.yaml \
    --config configs/baseline.yaml \
    --device 0 \
    --tensorboard

Resume a stopped run
--------------------
python train_yolov8.py \
    --data data/timmies_data.yaml \
    --resume runs/syde770_pa3/baseline_run/weights/last.pt
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shlex
import sys
import time
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import yaml

IMAGE_EXTENSIONS = {
    ".bmp",
    ".dng",
    ".jpeg",
    ".jpg",
    ".mpo",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

ASSIGNMENT_NAMES = {0: "timmies", 1: "cup"}


def add_bool_flag(
    parser: argparse.ArgumentParser,
    name: str,
    *,
    default: bool | None,
    help_enable: str,
    help_disable: str | None = None,
) -> None:
    """Add --flag / --no-flag pair with a None-capable default."""
    dest = name.replace("-", "_")
    group = parser.add_mutually_exclusive_group(required=False)
    group.add_argument(f"--{name}", dest=dest, action="store_true", help=help_enable)
    group.add_argument(
        f"--no-{name}",
        dest=dest,
        action="store_false",
        help=help_disable or f"Disable {help_enable.lower()}",
    )
    parser.set_defaults(**{dest: default})


def parse_optional_number(value: str | None) -> int | float | None:
    """Parse int/float strings while preserving None."""
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    try:
        if any(ch in text.lower() for ch in [".", "e"]):
            return float(text)
        return int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a number, got: {value}") from exc


def parse_batch(value: str | None) -> int | float | None:
    """Batch can be int, -1, or a float utilization fraction such as 0.70."""
    return parse_optional_number(value)


def parse_device(value: str | None) -> str | int | list[int] | None:
    """
    Device examples supported by Ultralytics:
    - None
    - "cpu"
    - "mps"
    - 0
    - [0, 1]
    - -1
    - [-1, -1]
    """
    if value is None:
        return None
    text = str(value).strip()
    if text == "":
        return None
    lower = text.lower()
    if lower in {"cpu", "mps", "cuda", "npu"} or ":" in text:
        return text
    if "," in text:
        parts = [p.strip() for p in text.split(",") if p.strip()]
        try:
            return [int(p) for p in parts]
        except ValueError:
            return text
    try:
        return int(text)
    except ValueError:
        return text


def parse_cache(value: str | None) -> bool | str | None:
    """Parse cache option accepted by Ultralytics: False, True/ram, or disk."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"false", "0", "none", "off"}:
        return False
    if text in {"true", "1", "ram", "on"}:
        return "ram" if text == "ram" else True
    if text == "disk":
        return "disk"
    raise argparse.ArgumentTypeError("cache must be one of: false, true, ram, disk")


def load_yaml_file(path: Path) -> dict[str, Any]:
    """Load a YAML file into a dictionary."""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping at {path}, got {type(data).__name__}")
    return data


def save_yaml_file(path: Path, data: dict[str, Any]) -> None:
    """Save a mapping as YAML."""
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def json_ready(value: Any) -> Any:
    """Convert values into JSON-serializable structures."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    return value


def normalize_names(names: Any) -> dict[int, str]:
    """Return class names as an int->str mapping."""
    if isinstance(names, dict):
        normalized: dict[int, str] = {}
        for k, v in names.items():
            normalized[int(k)] = str(v)
        return normalized
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    raise ValueError("data.yaml 'names' must be either a dict or a list")


def resolve_dataset_root(data_yaml_path: Path, data_cfg: dict[str, Any]) -> Path:
    """Resolve the dataset root from the YAML file."""
    root = data_yaml_path.parent
    path_value = data_cfg.get("path")
    if path_value:
        candidate = Path(str(path_value)).expanduser()
        root = candidate if candidate.is_absolute() else (data_yaml_path.parent / candidate).resolve()
    return root.resolve()


def resolve_split_entries(entry: Any, dataset_root: Path) -> list[Path]:
    """Resolve train/val/test entries from a YAML value into file system paths."""
    if entry is None or entry == "":
        return []
    if isinstance(entry, (list, tuple)):
        paths: list[Path] = []
        for item in entry:
            paths.extend(resolve_split_entries(item, dataset_root))
        return paths
    p = Path(str(entry)).expanduser()
    if p.is_absolute():
        return [p]
    return [(dataset_root / p).resolve()]


def count_images_from_entry(entry_path: Path) -> int:
    """Count images for a dataset entry that is either a directory or a txt file."""
    if entry_path.is_dir():
        return sum(1 for p in entry_path.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    if entry_path.is_file():
        if entry_path.suffix.lower() == ".txt":
            count = 0
            with entry_path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        count += 1
            return count
        if entry_path.suffix.lower() in IMAGE_EXTENSIONS:
            return 1
    return 0


def inspect_dataset(data_yaml_path: Path, *, strict_class_check: bool = True) -> dict[str, Any]:
    """Inspect the dataset config and return a small summary."""
    data_cfg = load_yaml_file(data_yaml_path)
    if "names" not in data_cfg:
        raise ValueError(f"{data_yaml_path} is missing the required 'names' field")

    names = normalize_names(data_cfg["names"])
    names_lower = {k: v.strip().lower() for k, v in names.items()}
    expected_lower = {k: v.lower() for k, v in ASSIGNMENT_NAMES.items()}

    if strict_class_check and names_lower != expected_lower:
        raise ValueError(
            "Assignment class mapping mismatch.\n"
            f"Expected: {ASSIGNMENT_NAMES}\n"
            f"Found:    {names}\n"
            "Fix data.yaml so the class IDs are exactly:\n"
            '  0: "timmies"\n'
            '  1: "cup"'
        )

    dataset_root = resolve_dataset_root(data_yaml_path, data_cfg)

    train_paths = resolve_split_entries(data_cfg.get("train"), dataset_root)
    val_paths = resolve_split_entries(data_cfg.get("val"), dataset_root)
    test_paths = resolve_split_entries(data_cfg.get("test"), dataset_root)

    train_count = sum(count_images_from_entry(p) for p in train_paths)
    val_count = sum(count_images_from_entry(p) for p in val_paths)
    test_count = sum(count_images_from_entry(p) for p in test_paths)

    if train_count == 0:
        raise FileNotFoundError(
            "No training images were found from data.yaml. "
            "Check the 'path' and 'train' entries in your dataset YAML."
        )
    if val_count == 0:
        raise FileNotFoundError(
            "No validation images were found from data.yaml. "
            "Check the 'path' and 'val' entries in your dataset YAML."
        )

    return {
        "data_yaml": str(data_yaml_path),
        "dataset_root": str(dataset_root),
        "names": names,
        "train_entries": [str(p) for p in train_paths],
        "val_entries": [str(p) for p in val_paths],
        "test_entries": [str(p) for p in test_paths],
        "train_images": train_count,
        "val_images": val_count,
        "test_images": test_count,
    }


def package_available(module_name: str) -> bool:
    """Check whether an import is available without importing it."""
    return importlib.util.find_spec(module_name) is not None


def ensure_optional_tracking_dependencies(
    *,
    wandb_enabled: bool,
    mlflow_enabled: bool,
    clearml_enabled: bool,
) -> None:
    """Fail early when the user enabled a tracker but did not install its package."""
    missing: list[str] = []
    if wandb_enabled and not package_available("wandb"):
        missing.append("wandb")
    if mlflow_enabled and not package_available("mlflow"):
        missing.append("mlflow")
    if clearml_enabled and not package_available("clearml"):
        missing.append("clearml")

    if missing:
        missing_str = ", ".join(missing)
        raise RuntimeError(
            f"Missing optional tracking package(s): {missing_str}\n"
            "Install the missing package(s) or disable the corresponding tracker flag."
        )


def maybe_wandb_login(api_key: str | None) -> None:
    """Log in to W&B if an API key was provided."""
    if not api_key:
        return
    import wandb  # imported lazily

    wandb.login(key=api_key)


def set_env_if_present(env_name: str, value: Any, changes: dict[str, str | None]) -> None:
    """Set an environment variable and remember the previous value."""
    if value is None or value == "":
        return
    if env_name not in changes:
        changes[env_name] = os.environ.get(env_name)
    os.environ[env_name] = str(value)


def build_train_kwargs(config: dict[str, Any], data_yaml: Path) -> dict[str, Any]:
    """Keep only keys that are safe to forward to model.train()."""
    allowed = {
        "model",
        "data",
        "epochs",
        "imgsz",
        "batch",
        "save",
        "save_period",
        "cache",
        "device",
        "workers",
        "project",
        "name",
        "exist_ok",
        "pretrained",
        "optimizer",
        "lr0",
        "lrf",
        "momentum",
        "weight_decay",
        "patience",
        "seed",
        "deterministic",
        "single_cls",
        "classes",
        "rect",
        "multi_scale",
        "cos_lr",
        "close_mosaic",
        "resume",
        "amp",
        "freeze",
        "plots",
        "val",
        "compile",
        "hsv_h",
        "hsv_s",
        "hsv_v",
        "degrees",
        "translate",
        "scale",
        "shear",
        "perspective",
        "flipud",
        "fliplr",
        "mosaic",
        "mixup",
        "save_json",
        "verbose",
        "time",
    }

    train_kwargs = {}
    for key in allowed:
        if key in config and config[key] is not None:
            train_kwargs[key] = config[key]

    train_kwargs["data"] = str(data_yaml)
    return train_kwargs


def best_effort_metric_dict(metrics: Any) -> dict[str, Any]:
    """Extract useful fields from an Ultralytics metrics object."""
    out: dict[str, Any] = {}
    if metrics is None:
        return out

    # Generic dictionary access if available
    results_dict = getattr(metrics, "results_dict", None)
    if isinstance(results_dict, dict):
        for k, v in results_dict.items():
            try:
                out[str(k)] = float(v)
            except Exception:
                out[str(k)] = json_ready(v)

    # Detection metrics
    box = getattr(metrics, "box", None)
    if box is not None:
        for key in ("map", "map50", "map75"):
            value = getattr(box, key, None)
            if value is not None:
                try:
                    out[f"box_{key}"] = float(value)
                except Exception:
                    out[f"box_{key}"] = json_ready(value)

        maps = getattr(box, "maps", None)
        if maps is not None:
            try:
                out["box_maps_per_class"] = [float(v) for v in maps]
            except Exception:
                out["box_maps_per_class"] = json_ready(maps)

    fitness = getattr(metrics, "fitness", None)
    if fitness is not None:
        try:
            out["fitness"] = float(fitness)
        except Exception:
            out["fitness"] = json_ready(fitness)

    return out


def infer_run_dir(model: Any, train_kwargs: dict[str, Any]) -> Path | None:
    """Infer the save directory after training."""
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        save_dir = getattr(trainer, "save_dir", None)
        if save_dir:
            return Path(str(save_dir)).resolve()

    project = train_kwargs.get("project")
    name = train_kwargs.get("name")
    if project and name:
        return (Path(str(project)).expanduser() / str(name)).resolve()
    return None


def safe_path_from_attr(obj: Any, attr_name: str) -> str | None:
    """Convert a Path-like trainer attribute to a string if it exists."""
    value = getattr(obj, attr_name, None)
    if value:
        return str(Path(str(value)).resolve())
    return None


def print_header(title: str) -> None:
    """Pretty console section header."""
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def parse_args() -> argparse.Namespace:
    """CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Train a YOLOv8 detector for SYDE 770 PA3",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("--data", required=True, help="Path to your dataset YAML file.")
    parser.add_argument(
        "--config",
        "--cfg",
        dest="config",
        default=None,
        help="Optional training config YAML for reproducible runs.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Pretrained YOLOv8 weights to fine-tune, e.g. yolov8n.pt or yolov8s.pt.",
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Path to last.pt to resume an interrupted run.",
    )

    # Core training args
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=None, help="Image size.")
    parser.add_argument("--batch", type=parse_batch, default=None, help="Batch size or auto mode, e.g. 16 or -1.")
    parser.add_argument(
        "--device",
        type=parse_device,
        default=None,
        help='Device, e.g. "0", "0,1", "-1", "-1,-1", "cpu", or "mps".',
    )
    parser.add_argument("--workers", type=int, default=None, help="Data loader workers.")
    parser.add_argument("--project", default=None, help="Root directory for run outputs.")
    parser.add_argument("--name", default=None, help="Run name.")
    parser.add_argument("--optimizer", default=None, help="Optimizer: auto, SGD, AdamW, etc.")
    parser.add_argument("--lr0", type=float, default=None, help="Initial learning rate.")
    parser.add_argument("--lrf", type=float, default=None, help="Final learning-rate fraction.")
    parser.add_argument("--momentum", type=float, default=None, help="Momentum.")
    parser.add_argument("--weight-decay", dest="weight_decay", type=float, default=None, help="Weight decay.")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience.")
    parser.add_argument("--freeze", type=int, default=None, help="Freeze first N layers.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument(
        "--cache",
        type=parse_cache,
        default=None,
        help="Dataset cache mode: false, true, ram, or disk.",
    )
    parser.add_argument("--save-period", dest="save_period", type=int, default=None, help="Extra checkpoint period.")
    parser.add_argument("--time", type=float, default=None, help="Maximum training time in hours.")

    # Boolean training args
    add_bool_flag(parser, "exist-ok", default=None, help_enable="Allow reusing an existing run directory.")
    add_bool_flag(parser, "amp", default=None, help_enable="Enable mixed precision.")
    add_bool_flag(parser, "plots", default=None, help_enable="Save plots and visual training artifacts.")
    add_bool_flag(parser, "val", default=None, help_enable="Run validation during training.")
    add_bool_flag(parser, "cos-lr", default=None, help_enable="Use a cosine LR schedule.")
    add_bool_flag(parser, "deterministic", default=None, help_enable="Use deterministic training ops.")
    add_bool_flag(parser, "single-cls", default=None, help_enable="Train all objects as one class.")
    add_bool_flag(parser, "rect", default=None, help_enable="Use rectangular batches.")
    parser.add_argument("--multi-scale", dest="multi_scale", type=float, default=None, help="Multi-scale range, e.g. 0.25 for 0.75x to 1.25x.")
    add_bool_flag(parser, "compile", default=None, help_enable="Enable torch.compile if supported.")

    # Augmentation args
    parser.add_argument("--close-mosaic", dest="close_mosaic", type=int, default=None, help="Disable mosaic for final N epochs.")
    parser.add_argument("--hsv-h", dest="hsv_h", type=float, default=None, help="Hue augmentation fraction.")
    parser.add_argument("--hsv-s", dest="hsv_s", type=float, default=None, help="Saturation augmentation fraction.")
    parser.add_argument("--hsv-v", dest="hsv_v", type=float, default=None, help="Value/brightness augmentation fraction.")
    parser.add_argument("--degrees", type=float, default=None, help="Rotation augmentation range.")
    parser.add_argument("--translate", type=float, default=None, help="Translation augmentation fraction.")
    parser.add_argument("--scale", type=float, default=None, help="Scale augmentation fraction.")
    parser.add_argument("--shear", type=float, default=None, help="Shear augmentation range.")
    parser.add_argument("--perspective", type=float, default=None, help="Perspective augmentation fraction.")
    parser.add_argument("--flipud", type=float, default=None, help="Vertical flip probability.")
    parser.add_argument("--fliplr", type=float, default=None, help="Horizontal flip probability.")
    parser.add_argument("--mosaic", type=float, default=None, help="Mosaic augmentation probability.")
    parser.add_argument("--mixup", type=float, default=None, help="MixUp augmentation probability.")

    # Tracking / reporting
    add_bool_flag(parser, "tensorboard", default=None, help_enable="Enable TensorBoard logging.")
    add_bool_flag(parser, "wandb", default=None, help_enable="Enable Weights & Biases logging.")
    add_bool_flag(parser, "mlflow", default=None, help_enable="Enable MLflow logging.")
    add_bool_flag(parser, "clearml", default=None, help_enable="Enable ClearML logging.")
    parser.add_argument("--wandb-api-key", default=None, help="Optional W&B API key for non-interactive login.")
    parser.add_argument("--mlflow-uri", default=None, help="Optional MLflow tracking URI.")
    parser.add_argument("--mlflow-experiment", default=None, help="Optional MLflow experiment name.")
    parser.add_argument("--mlflow-run-name", default=None, help="Optional MLflow run name.")
    add_bool_flag(
        parser,
        "keep-mlflow-run-active",
        default=None,
        help_enable="Keep the MLflow run open after training.",
    )

    add_bool_flag(parser, "final-val", default=None, help_enable="Run a final evaluation on the best checkpoint.")
    parser.add_argument(
        "--eval-split",
        choices=["train", "val", "test"],
        default=None,
        help="Dataset split to use for the final evaluation.",
    )
    parser.add_argument(
        "--notes",
        default=None,
        help="Optional free-text notes to save into the run summary.",
    )
    add_bool_flag(
        parser,
        "strict-class-check",
        default=None,
        help_enable='Require data.yaml names to match 0:"timmies", 1:"cup".',
    )
    add_bool_flag(
        parser,
        "dry-run",
        default=None,
        help_enable="Validate config and print the resolved settings without training.",
    )

    return parser.parse_args()


def build_effective_config(args: argparse.Namespace, data_yaml: Path) -> dict[str, Any]:
    """Merge script defaults, optional config YAML, and CLI overrides."""
    defaults: dict[str, Any] = {
        "model": "yolov8s.pt",
        "epochs": 100,
        "imgsz": 640,
        "batch": 16,
        "device": None,
        "workers": 8,
        "project": "runs/syde770_pa3",
        "name": None,
        "optimizer": "auto",
        "lr0": None,
        "lrf": None,
        "momentum": None,
        "weight_decay": None,
        "patience": 30,
        "freeze": None,
        "cache": False,
        "save_period": -1,
        "time": None,
        "exist_ok": False,
        "amp": True,
        "plots": True,
        "val": True,
        "cos_lr": False,
        "deterministic": True,
        "single_cls": False,
        "rect": False,
        "multi_scale": 0.0,
        "compile": False,
        "close_mosaic": 10,
        "hsv_h": None,
        "hsv_s": None,
        "hsv_v": None,
        "degrees": None,
        "translate": None,
        "scale": None,
        "shear": None,
        "perspective": None,
        "flipud": None,
        "fliplr": None,
        "mosaic": None,
        "mixup": None,
        "tensorboard": True,
        "wandb": False,
        "mlflow": False,
        "clearml": False,
        "wandb_api_key": None,
        "mlflow_uri": None,
        "mlflow_experiment": None,
        "mlflow_run_name": None,
        "keep_mlflow_run_active": False,
        "final_val": True,
        "eval_split": "val",
        "notes": None,
        "strict_class_check": True,
        "dry_run": False,
    }

    file_config: dict[str, Any] = {}
    if args.config:
        file_config = load_yaml_file(Path(args.config).expanduser().resolve())

    config = deepcopy(defaults)
    config.update(file_config)

    cli_values = vars(args)
    for key, value in cli_values.items():
        if key in {"config"}:
            continue
        if value is not None:
            config[key] = value

    if not config.get("name"):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        config["name"] = f"yolov8_{timestamp}"

    config["data"] = str(data_yaml)

    return config


def main() -> int:
    """Program entrypoint."""
    args = parse_args()

    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    config = build_effective_config(args, data_yaml)
    dataset_info = inspect_dataset(
        data_yaml,
        strict_class_check=bool(config.get("strict_class_check", True)),
    )

    print_header("Dataset summary")
    print(json.dumps(dataset_info, indent=2))

    if config["eval_split"] == "test" and not dataset_info["test_entries"]:
        raise ValueError(
            "You asked for --eval-split test, but your data.yaml does not define a test split."
        )

    train_kwargs = build_train_kwargs(config, data_yaml)

    # Resume is handled separately in a way that matches the official docs:
    # model = YOLO('last.pt'); model.train(resume=True)
    resume_path = config.get("resume")
    if resume_path:
        resume_path = str(Path(str(resume_path)).expanduser().resolve())
        actual_train_call = {"resume": True, "checkpoint": resume_path}
    else:
        actual_train_call = deepcopy(train_kwargs)

    print_header("Resolved training kwargs")
    print(json.dumps(json_ready(actual_train_call), indent=2))

    if config["dry_run"]:
        print("\nDry run complete. No training started.")
        return 0

    if not package_available("ultralytics"):
        raise RuntimeError(
            "The 'ultralytics' package is not installed.\n"
            "Install PyTorch for your CUDA version first, then install ultralytics.\n"
            "See README.md in this bundle for the exact commands."
        )

    ensure_optional_tracking_dependencies(
        wandb_enabled=bool(config["wandb"]),
        mlflow_enabled=bool(config["mlflow"]),
        clearml_enabled=bool(config["clearml"]),
    )

    from ultralytics import YOLO, settings

    settings_keys = ["tensorboard", "wandb", "mlflow", "clearml"]
    original_settings = {k: settings.get(k) for k in settings_keys}
    settings.update(
        {
            "tensorboard": bool(config["tensorboard"]),
            "wandb": bool(config["wandb"]),
            "mlflow": bool(config["mlflow"]),
            "clearml": bool(config["clearml"]),
        }
    )

    env_changes: dict[str, str | None] = {}
    start_time = time.time()

    try:
        maybe_wandb_login(config.get("wandb_api_key"))
        set_env_if_present("MLFLOW_TRACKING_URI", config.get("mlflow_uri"), env_changes)
        set_env_if_present("MLFLOW_EXPERIMENT_NAME", config.get("mlflow_experiment"), env_changes)
        set_env_if_present("MLFLOW_RUN", config.get("mlflow_run_name") or config.get("name"), env_changes)
        if config.get("keep_mlflow_run_active") is not None:
            set_env_if_present(
                "MLFLOW_KEEP_RUN_ACTIVE",
                str(bool(config["keep_mlflow_run_active"])).lower(),
                env_changes,
            )

        print_header("Starting training")
        if resume_path:
            print(f"Resuming from checkpoint: {resume_path}")
            model = YOLO(resume_path)
            train_metrics = model.train(resume=True)
        else:
            model = YOLO(config["model"])
            train_metrics = model.train(**train_kwargs)

        run_dir = infer_run_dir(model, actual_train_call)
        trainer = getattr(model, "trainer", None)
        best_ckpt = safe_path_from_attr(trainer, "best") if trainer is not None else None
        last_ckpt = safe_path_from_attr(trainer, "last") if trainer is not None else None

        final_val_metrics = {}
        final_val_dir = None
        if config["final_val"]:
            print_header(f"Running final evaluation on split='{config['eval_split']}'")
            eval_model_path = best_ckpt or last_ckpt or config["model"]
            eval_model = YOLO(eval_model_path)

            final_val_name = f"{config['name']}_{config['eval_split']}_eval"
            val_kwargs = {
                "data": str(data_yaml),
                "split": config["eval_split"],
                "imgsz": train_kwargs.get("imgsz"),
                "device": train_kwargs.get("device"),
                "workers": train_kwargs.get("workers"),
                "plots": True,
                "project": config["project"],
                "name": final_val_name,
                "verbose": True,
            }
            val_metrics_obj = eval_model.val(**{k: v for k, v in val_kwargs.items() if v is not None})
            final_val_metrics = best_effort_metric_dict(val_metrics_obj)
            final_val_dir = str((Path(config["project"]) / final_val_name).resolve())

        elapsed_sec = round(time.time() - start_time, 2)

        summary = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "command": shlex.join(sys.argv),
            "notes": config.get("notes"),
            "dataset": dataset_info,
            "tracking": {
                "tensorboard": bool(config["tensorboard"]),
                "wandb": bool(config["wandb"]),
                "mlflow": bool(config["mlflow"]),
                "clearml": bool(config["clearml"]),
            },
            "train_args": json_ready(actual_train_call),
            "train_metrics": best_effort_metric_dict(train_metrics),
            "run_dir": str(run_dir) if run_dir else None,
            "best_checkpoint": best_ckpt,
            "last_checkpoint": last_ckpt,
            "final_eval_split": config["eval_split"] if config["final_val"] else None,
            "final_eval_dir": final_val_dir,
            "final_eval_metrics": final_val_metrics,
            "elapsed_seconds": elapsed_sec,
        }

        print_header("Training summary")
        print(json.dumps(summary, indent=2))

        if run_dir:
            run_dir.mkdir(parents=True, exist_ok=True)
            save_yaml_file(run_dir / "effective_train_args.yaml", json_ready(actual_train_call))
            with (run_dir / "run_summary.json").open("w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            # Save the raw merged config as well for easier report writing.
            with (run_dir / "merged_script_config.json").open("w", encoding="utf-8") as f:
                json.dump(json_ready(config), f, indent=2)

            print(f"\nSaved summary files into: {run_dir}")

            if config["tensorboard"]:
                print("\nTensorBoard command:")
                print(f"  tensorboard --logdir {Path(config['project']).resolve()}")

        return 0

    finally:
        # Restore environment variables
        for env_name, previous_value in env_changes.items():
            if previous_value is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = previous_value

        # Restore Ultralytics settings to avoid persistent side effects
        settings.update(original_settings)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nTraining interrupted by user.", file=sys.stderr)
        raise SystemExit(130)
