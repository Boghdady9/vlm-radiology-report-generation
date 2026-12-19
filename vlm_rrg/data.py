"""Local CSV manifests, images and chat-formatted training records."""

import csv
from pathlib import Path

from PIL import Image

TRAINING_FIELDS = ["study_id", "image", "report"]
INFERENCE_FIELDS = ["study_id", "image"]
IMAGE_FORMATS = ("PNG", "JPEG")


def _image_path(root, value, line):
    relative = Path(value)
    target = (root / relative).resolve()
    if relative.is_absolute() or not target.is_relative_to(root) or not target.is_file():
        raise ValueError(f"Invalid image path on line {line}")
    try:
        with Image.open(target, formats=IMAGE_FORMATS) as source:
            source.verify()
    except (OSError, SyntaxError):
        # The original message holds the path, which can contain patient IDs.
        raise ValueError(f"Unreadable image on line {line}") from None
    return target


def read_manifest(path, training):
    """Read one image per study, with paths relative to the manifest directory.

    Error messages give line numbers only, never the contents of a record.
    """
    path = Path(path)
    root = path.resolve().parent
    fields = TRAINING_FIELDS if training else INFERENCE_FIELDS
    rows, seen = [], set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != fields:
            raise ValueError(f"Expected exactly these columns: {fields}")
        for row in reader:
            line = reader.line_num
            if None in row or not all((row[name] or "").strip() for name in fields):
                raise ValueError(f"Blank or malformed record on line {line}")
            study_id = row["study_id"].strip()
            if study_id in seen:
                raise ValueError(f"Duplicate study ID on line {line}")
            seen.add(study_id)
            rows.append({**row, "study_id": study_id, "image": _image_path(root, row["image"], line)})
    if not rows:
        raise ValueError("Empty manifest")
    return rows


def read_image(path):
    try:
        with Image.open(path, formats=IMAGE_FORMATS) as image:
            return image.convert("RGB")
    except (OSError, SyntaxError):
        raise ValueError("An image could not be decoded; its path is withheld") from None


def _system_turn(prompt):
    if not prompt.get("system"):
        return []
    return [{"role": "system", "content": [{"type": "text", "text": prompt["system"]}]}]


def training_messages(image, report, prompt):
    """Text before image: the order used in the recovered training notebook."""
    return _system_turn(prompt) + [
        {"role": "user", "content": [
            {"type": "text", "text": prompt["instruction"]},
            {"type": "image", "image": image},
        ]},
        {"role": "assistant", "content": [{"type": "text", "text": report}]},
    ]


def inference_messages(prompt):
    """Image before text: the order used in the recovered inference loop."""
    return _system_turn(prompt) + [
        {"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": prompt["instruction"]},
        ]},
    ]


class ConversationDataset:
    """Decode images on demand instead of holding them all in memory."""

    def __init__(self, rows, prompt):
        self._rows = rows
        self._prompt = prompt

    def __len__(self):
        return len(self._rows)

    def __getitem__(self, index):
        row = self._rows[index]
        return {"messages": training_messages(read_image(row["image"]), row["report"], self._prompt)}
