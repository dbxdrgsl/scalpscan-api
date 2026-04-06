from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TargetDefinition:
    raw_field: str
    korean_name: str
    english_name: str
    english_description: str


TARGET_DEFINITIONS = [
    TargetDefinition("value_1", "미세각질", "micro_flaking", "fine keratin / micro-flaking"),
    TargetDefinition("value_2", "피지과다", "excess_sebum", "excess sebum / oily scalp"),
    TargetDefinition("value_3", "모낭사이홍반", "interfollicular_erythema", "interfollicular erythema / redness"),
    TargetDefinition("value_4", "모낭홍반농포", "follicular_pustules", "follicular pustules / inflamed follicular lesions"),
    TargetDefinition("value_5", "비듬", "dandruff", "dandruff"),
    TargetDefinition("value_6", "탈모", "hair_loss", "hair loss / alopecia"),
]

TARGET_NAMES = [target.english_name for target in TARGET_DEFINITIONS]
TARGET_BY_RAW_FIELD = {target.raw_field: target for target in TARGET_DEFINITIONS}

SEVERITY_LABELS = {
    0: ("양호", "healthy"),
    1: ("경증", "mild"),
    2: ("중등도", "moderate"),
    3: ("중증", "severe"),
}

VIEW_CODES = {
    "TH": "top",
    "LH": "left",
    "RH": "right",
    "BH": "back",
}

ARCHIVE_ALIASES = {
    "비듬_1": "비듬_1.경증",
}

ARCHIVE_ENGLISH = {
    "미세각질": "micro_flaking",
    "피지과다": "excess_sebum",
    "모낭사이홍반": "interfollicular_erythema",
    "모낭홍반농포": "follicular_pustules",
    "비듬": "dandruff",
    "탈모": "hair_loss",
    "양호": "healthy",
    "경증": "mild",
    "중등도": "moderate",
    "중증": "severe",
}


def normalize_archive_stem(path_or_name: str | Path) -> str:
    name = Path(path_or_name).stem
    if name.endswith("(1)"):
        name = name[:-3]
    if "]" in name:
        name = name.split("]", 1)[1]
    return ARCHIVE_ALIASES.get(name, name)


def archive_suffix_to_english(suffix: str) -> str:
    translated = suffix
    for korean, english in ARCHIVE_ENGLISH.items():
        translated = translated.replace(korean, english)
    return translated


def extract_image_stem(image_file_name: str) -> str:
    return Path(image_file_name).stem


def extract_subject_key(image_file_name: str) -> str:
    parts = Path(image_file_name).stem.split("_")
    if len(parts) >= 2:
        return "_".join(parts[:2])
    return Path(image_file_name).stem


def extract_capture_timestamp(image_file_name: str) -> str:
    parts = Path(image_file_name).stem.split("_")
    if len(parts) >= 3:
        return parts[2]
    return ""


def extract_capture_position(image_file_name: str) -> str:
    parts = Path(image_file_name).stem.split("_")
    if len(parts) >= 4:
        return parts[3]
    return ""


def extract_view_code(image_file_name: str) -> str:
    parts = Path(image_file_name).stem.split("_")
    return parts[-1] if parts else ""
