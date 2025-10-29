"""Runs a model checkpoint in a LIBERO simulation environment with reasoning overlays."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import draccus
import numpy as np
import tqdm
from libero.libero import benchmark

from prismatic.conf import ModelConfig, ModelRegistry

from experiments.common.reasoning_viz import (
    draw_bboxes,
    draw_gripper,
    draw_interactive,
    make_reasoning_image,
)
from experiments.libero.utils import (
    ACTION_DIM,
    DATE_TIME,
    get_action,
    get_image_resize_size,
    get_libero_dummy_action,
    get_libero_env,
    get_libero_image,
    get_model,
    invert_gripper_action,
    normalize_gripper_action,
    save_rollout_video,
    set_seed_everywhere,
)

MAX_STEPS_BY_SUITE = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclass
class GenerateConfig:
    # Model configuration
    model: ModelConfig = field(
        default_factory=ModelConfig.get_choice_class(ModelRegistry.REPRODUCTION_7B.model_id)
    )
    model_family: str = "llava"
    pretrained_checkpoint: Union[str, Path] = ""

    # Evaluation parameters
    task_suite_name: str = "libero_spatial"
    num_steps_wait: int = 10
    num_trials_per_task: int = 5
    max_steps_override: Optional[int] = None
    reasoning_overlay: bool = True

    # Misc utilities
    seed: int = 7
    hf_token: Optional[Union[str, Path]] = Path(".hf_token")
    rollout_dir: Path = Path("./rollouts/libero")
    video_fps: int = 30
    run_id_note: Optional[str] = None

    # Internal
    unnorm_key: Optional[str] = None


@draccus.wrap()
def eval_libero(cfg: GenerateConfig) -> None:
    assert cfg.pretrained_checkpoint not in (None, ""), "cfg.pretrained_checkpoint must not be empty"

    set_seed_everywhere(cfg.seed)

    cfg.unnorm_key = cfg.unnorm_key or cfg.task_suite_name

    model = get_model(cfg)

    if cfg.unnorm_key not in model.norm_stats and f"{cfg.unnorm_key}_no_noops" in model.norm_stats:
        cfg.unnorm_key = f"{cfg.unnorm_key}_no_noops"
    assert cfg.unnorm_key in model.norm_stats, (
        f"Action un-normalization key `{cfg.unnorm_key}` not found. Available keys: {list(model.norm_stats.keys())}"
    )

    resize_size = get_image_resize_size(cfg)

    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[cfg.task_suite_name]()
    num_tasks = task_suite.n_tasks

    total_episodes, total_successes = 0, 0

    print(
        f"Starting LIBERO evaluation for suite `{cfg.task_suite_name}` with checkpoint `{cfg.pretrained_checkpoint}`"
    )
    print(f"Run ID timestamp: {DATE_TIME}{'--' + cfg.run_id_note if cfg.run_id_note else ''}")

    for task_id in tqdm.tqdm(range(num_tasks), desc="Tasks"):
        task = task_suite.get_task(task_id)
        env, task_description = get_libero_env(task, resolution=256)
        initial_states = task_suite.get_task_init_states(task_id)

        task_successes = 0
        for episode_idx in range(cfg.num_trials_per_task):
            env.reset()
            init_state = initial_states[episode_idx % len(initial_states)]
            obs = env.set_init_state(init_state)

            replay_images = []
            max_steps = cfg.max_steps_override or MAX_STEPS_BY_SUITE.get(cfg.task_suite_name, 400)

            success = False
            t = 0
            while t < max_steps + cfg.num_steps_wait:
                if t < cfg.num_steps_wait:
                    obs, _, done, _ = env.step(get_libero_dummy_action())
                    if done:
                        success = True
                        break
                    t += 1
                    continue

                img = get_libero_image(obs, resize_size)
                display_image = img.copy()

                info_dict: dict = {}
                action = get_action(cfg, model, {"full_image": img}, task_description, info_dict=info_dict)
                assert action.shape == (ACTION_DIM,)

                reasoning_image = np.zeros_like(display_image)
                if cfg.reasoning_overlay and "decoded_tokens" in info_dict:
                    try:
                        reasoning_image, metadata = make_reasoning_image(
                            info_dict["decoded_tokens"], image_size=(display_image.shape[0], display_image.shape[1])
                        )
                        draw_gripper(display_image, metadata["gripper"])
                        draw_bboxes(display_image, metadata["bboxes"])
                        draw_interactive(display_image, getattr(model, "use_interactive", False))
                    except ValueError:
                        reasoning_image = np.zeros_like(display_image)
                stacked_image = np.concatenate([display_image, reasoning_image], axis=1)
                replay_images.append(stacked_image)

                action = normalize_gripper_action(action, binarize=True)
                action = invert_gripper_action(action)
                obs, _, done, _ = env.step(action.tolist())
                if done:
                    success = True
                    break
                t += 1

            total_episodes += 1
            if success:
                task_successes += 1
                total_successes += 1

            save_rollout_video(
                replay_images,
                total_episodes,
                success=success,
                task_description=task_description,
                rollout_dir=cfg.rollout_dir,
                fps=cfg.video_fps,
            )

            print(
                f"Task `{task_description}` episode {episode_idx + 1}/{cfg.num_trials_per_task}: "
                f"success={success}. Task success rate={task_successes / (episode_idx + 1):.2f}. "
                f"Overall success rate={total_successes / total_episodes:.2f}."
            )

    print(
        f"Completed {total_episodes} episodes. Overall success rate: "
        f"{(total_successes / total_episodes) if total_episodes else 0:.2f}."
    )


if __name__ == "__main__":
    eval_libero()
