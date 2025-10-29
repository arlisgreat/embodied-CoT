"""Utilities for evaluating policies in LIBERO simulation environments."""

from __future__ import annotations

import math
import os
import random
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import imageio
import numpy as np
import tensorflow as tf
import torch
from accelerate.utils import set_seed
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image

from prismatic.models import load_vla
from prismatic.models.materialize import VISION_BACKBONES

ACTION_DIM = 7
DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
np.set_printoptions(formatter={"float": lambda x: "{0:0.2f}".format(x)})


def set_seed_everywhere(seed: int) -> None:
    """Sets the random seed for Python, NumPy, and PyTorch functions."""
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def _resolve_hf_token(token_source: Optional[Union[str, Path]]) -> Optional[str]:
    """Best-effort Hugging Face token resolver that tolerates offline runs."""

    if token_source is None:
        return None

    if isinstance(token_source, Path):
        token_path = token_source.expanduser()
        if not token_path.exists():
            print(f"[!] HF token file `{token_path}` not found; proceeding without authentication.")
            return None

        token = token_path.read_text().strip()
        if not token:
            print(f"[!] HF token file `{token_path}` empty; proceeding without authentication.")
            return None
        return token

    env_value = os.environ.get(str(token_source))
    if env_value:
        env_value = env_value.strip()
        if env_value:
            return env_value
    print(
        f"[!] HF token environment `{token_source}` not set or empty; proceeding without authentication."
    )
    return None


def get_vla(cfg) -> torch.nn.Module:
    """Loads and returns a VLA model from checkpoint."""
    print(f"[*] Initializing evaluation with `{cfg.model_family}`")
    hf_token = _resolve_hf_token(cfg.hf_token)
    set_seed_everywhere(cfg.seed)
    print(f"Loading VLM from checkpoint: {cfg.pretrained_checkpoint}")
    vla = load_vla(cfg.pretrained_checkpoint, hf_token=hf_token, load_for_training=False)
    for param in vla.parameters():
        assert param.dtype == torch.float32, f"Loaded VLM parameter not in full precision: {param}"
    vla.vision_backbone.to(dtype=vla.vision_backbone.half_precision_dtype)
    vla.llm_backbone.to(dtype=vla.llm_backbone.half_precision_dtype)
    vla.to(dtype=vla.llm_backbone.half_precision_dtype)
    vla.to(DEVICE)
    return vla


def get_model(cfg):
    """Load model for evaluation."""
    if cfg.model_family == "llava":
        model = get_vla(cfg)
    else:
        raise ValueError("Unexpected `model_family` found in config.")
    print(f"Loaded model: {type(model)}")
    return model


def get_image_resize_size(cfg) -> Union[int, Tuple[int, int]]:
    if cfg.model_family == "llava":
        return VISION_BACKBONES[cfg.model.vision_backbone_id]["kwargs"]["default_image_size"]
    raise ValueError("Unexpected `model_family` found in config.")


def get_vla_action(
    model,
    obs: Dict[str, np.ndarray],
    task_label: str,
    unnorm_key: str,
    info_dict: Optional[dict] = None,
):
    image = Image.fromarray(obs["full_image"]).convert("RGB")
    prediction = model.predict_action(
        image, task_label, unnorm_key=unnorm_key, do_sample=False, info_dict=info_dict
    )
    if isinstance(prediction, tuple):
        action, _ = prediction
    else:
        action = prediction
    return action


def get_action(cfg, model, obs: Dict[str, np.ndarray], task_label: str, info_dict: Optional[dict] = None):
    if cfg.model_family != "llava":
        raise ValueError("Unexpected `model_family` found in config.")
    return get_vla_action(model, obs, task_label, cfg.unnorm_key, info_dict=info_dict)


def normalize_gripper_action(action: np.ndarray, binarize: bool = True) -> np.ndarray:
    adjusted = action.copy()
    orig_low, orig_high = 0.0, 1.0
    adjusted[..., -1] = 2 * (adjusted[..., -1] - orig_low) / (orig_high - orig_low) - 1
    if binarize:
        adjusted[..., -1] = np.sign(adjusted[..., -1])
    return adjusted


def invert_gripper_action(action: np.ndarray) -> np.ndarray:
    adjusted = action.copy()
    adjusted[..., -1] = adjusted[..., -1] * -1.0
    return adjusted


def get_libero_env(task, resolution: int = 256):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(0)
    return env, task_description


def get_libero_dummy_action() -> Sequence[float]:
    """Get dummy/no-op action, used to roll out the simulation while the robot does nothing."""
    return [0, 0, 0, 0, 0, 0, -1]


def resize_image(img: np.ndarray, resize_size: Tuple[int, int]) -> np.ndarray:
    img = tf.image.encode_jpeg(img)
    img = tf.io.decode_image(img, expand_animations=False, dtype=tf.uint8)
    img = tf.image.resize(img, resize_size, method="lanczos3", antialias=True)
    img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
    return img.numpy()


def get_libero_image(obs: Dict[str, np.ndarray], resize_size: Union[int, Tuple[int, int]]) -> np.ndarray:
    if isinstance(resize_size, int):
        resize_size = (resize_size, resize_size)
    img = obs["agentview_image"]
    img = img[::-1, ::-1]  # rotate 180 degrees to match training preprocessing
    return resize_image(img, resize_size)


def save_rollout_video(
    rollout_images: Sequence[np.ndarray],
    idx: int,
    success: bool,
    task_description: str,
    *,
    rollout_dir: Path,
    fps: int = 30,
) -> Path:
    rollout_dir.mkdir(parents=True, exist_ok=True)
    processed_task_description = task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    mp4_path = rollout_dir / f"{DATE_TIME}--episode={idx}--success={success}--task={processed_task_description}.mp4"
    video_writer = imageio.get_writer(str(mp4_path), fps=fps)
    for img in rollout_images:
        video_writer.append_data(img)
    video_writer.close()
    print(f"Saved rollout MP4 at path {mp4_path}")
    return mp4_path


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Converts quaternion to axis-angle format."""
    quat = quat.copy()
    quat = quat.astype(np.float64)
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(float(den), 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


__all__ = [
    "ACTION_DIM",
    "DATE",
    "DATE_TIME",
    "DEVICE",
    "get_action",
    "get_image_resize_size",
    "get_libero_dummy_action",
    "get_libero_env",
    "get_libero_image",
    "get_model",
    "invert_gripper_action",
    "normalize_gripper_action",
    "quat2axisangle",
    "save_rollout_video",
    "set_seed_everywhere",
]
