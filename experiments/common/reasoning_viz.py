"""Utilities for visualizing reasoning tokens alongside camera images."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

from prismatic.util.cot_utils import CotTag, get_cot_tags_list


def _resolve_img_size(img: np.ndarray, img_size: Optional[Sequence[int]]) -> Tuple[int, int]:
    if img_size is None:
        height, width = img.shape[:2]
        return width, height
    if len(img_size) != 2:
        raise ValueError("`img_size` must contain two elements: (width, height).")
    return int(img_size[0]), int(img_size[1])


def write_text(image: np.ndarray, text: Iterable[str], size: float, location: Tuple[int, int], line_max_length: int) -> None:
    next_x, next_y = location

    for line in text:
        x, y = next_x, next_y

        for i in range(0, len(line), line_max_length):
            line_chunk = line[i : i + line_max_length]
            cv2.putText(image, line_chunk, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), 1, cv2.LINE_AA)
            y += 18

        next_y = max(y, next_y + 50)


def split_reasoning(text: str, tags: Sequence[str]) -> Dict[Optional[str], str]:
    new_parts: Dict[Optional[str], str] = {None: text}

    for tag in tags:
        parts = new_parts
        new_parts = dict()

        for key, value in parts.items():
            if tag in value:
                before, after = value.split(tag, maxsplit=1)
                new_parts[key] = before
                new_parts[tag] = after
            else:
                new_parts[key] = value

    return new_parts


def get_metadata(reasoning: Dict[str, str]) -> Dict[str, object]:
    metadata: Dict[str, object] = {"gripper": [[0, 0]], "bboxes": dict()}

    if f" {CotTag.GRIPPER_POSITION.value}" in reasoning:
        gripper_pos = reasoning[f" {CotTag.GRIPPER_POSITION.value}"]
        gripper_pos = gripper_pos.split("[")[-1]
        gripper_pos = gripper_pos.split("]")[0]
        if gripper_pos.strip():
            coords = [int(x) for x in gripper_pos.split(",")]
            gripper_path = [(coords[2 * i], coords[2 * i + 1]) for i in range(len(coords) // 2)]
            metadata["gripper"] = gripper_path

    if f" {CotTag.VISIBLE_OBJECTS.value}" in reasoning:
        for sample in reasoning[f" {CotTag.VISIBLE_OBJECTS.value}"].split("]"):
            obj = sample.split("[")[0]
            if obj == "":
                continue
            coords = [int(n) for n in sample.split("[")[-1].split(",")]
            metadata["bboxes"][obj] = coords

    return metadata


def resize_pos(pos: Sequence[int], img_size: Tuple[int, int]) -> Tuple[int, int]:
    return tuple((int(x) * size) // 256 for x, size in zip(pos, img_size))


def draw_gripper(img: np.ndarray, pos_list: Sequence[Tuple[int, int]], img_size: Optional[Sequence[int]] = None) -> None:
    width, height = _resolve_img_size(img, img_size)
    for i, pos in enumerate(reversed(pos_list)):
        scaled = resize_pos(pos, (width, height))
        scale = 255 - int(255 * i / max(len(pos_list), 1))
        cv2.circle(img, scaled, 6, (0, 0, 0), -1)
        cv2.circle(img, scaled, 5, (scale, scale, 255), -1)


def draw_interactive(img: np.ndarray, is_interactive: bool) -> None:
    if is_interactive:
        height, width = img.shape[:2]
        anchor = (10, max(int(height * 0.9), 20))
        cv2.putText(img, "Interactive", anchor, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(img, "Interactive", anchor, cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)


def name_to_random_color(name: str) -> Tuple[int, int, int]:
    return tuple((hash(name) // (256**i)) % 256 for i in range(3))


def draw_bboxes(img: np.ndarray, bboxes: Dict[str, Sequence[int]], img_size: Optional[Sequence[int]] = None) -> None:
    width, height = _resolve_img_size(img, img_size)
    for name, bbox in bboxes.items():
        cv2.rectangle(
            img,
            resize_pos((bbox[0], bbox[1]), (width, height)),
            resize_pos((bbox[2], bbox[3]), (width, height)),
            name_to_random_color(name),
            2,
        )
        cv2.putText(
            img,
            name,
            resize_pos((bbox[0], bbox[1] + 6), (width, height)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )


def make_reasoning_image(text: str, image_size: Tuple[int, int] = (480, 640)) -> Tuple[np.ndarray, Dict[str, object]]:
    if len(image_size) != 2:
        raise ValueError("`image_size` must contain two elements: (height, width).")
    image = np.zeros((int(image_size[0]), int(image_size[1]), 3), dtype=np.uint8)

    tags = [f" {tag}" for tag in get_cot_tags_list()]
    reasoning = split_reasoning(text, tags)

    display_lines = [tag + reasoning[tag] for tag in tags[:-1] if tag in reasoning]
    write_text(image, display_lines, 0.5, (10, 30), 70)

    return image, get_metadata(reasoning)


__all__ = [
    "draw_bboxes",
    "draw_gripper",
    "draw_interactive",
    "make_reasoning_image",
]
