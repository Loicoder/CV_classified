from __future__ import annotations
import re
from collections import defaultdict
from typing import Any


WEIGHTS = {
    "ngon_ngu_lap_trinh": 3.0,
    "ky_nang": 3.0,
    "ky_nang_khac": 1.5,
    "cong_nghe_su_dung": 4.0
}

def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _clean_skill(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split()).strip()
    return value or None


def _add_skills(
    values: Any,
    weight: float,
    scores: dict[str, float],
    names: dict[str, str],
) -> None:
    for value in _as_list(values):
        skill = _clean_skill(value)
        if not skill:
            continue

        key = skill.casefold()
        names.setdefault(key, skill)
        scores[key] += weight


def _contains_skill(skill: str, text: str) -> bool:
    pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"
    return re.search(pattern, text, flags=re.IGNORECASE) is not None

def _get_information(extracted: Any) -> dict[str, Any]:
    if not isinstance(extracted, dict):
        return {}

    value = extracted.get("information")
    if isinstance(value, dict):
        return value

    return extracted
    

def get_top_skills(extracted: dict[str, Any], top_n: int = 10) -> list[str]:
    if top_n <= 0:
        return []

    info = _get_information(extracted)
    scores: dict[str, float] = defaultdict(float)
    names: dict[str, str] = {}

    _add_skills(
        info.get("ngon_ngu_lap_trinh"),
        WEIGHTS["ngon_ngu_lap_trinh"], scores, names,
    )
    _add_skills(
        info.get("ky_nang"), WEIGHTS["ky_nang"], scores, names,
    )
    _add_skills(
        info.get("ky_nang_khac"), WEIGHTS["ky_nang_khac"], scores, names,
    )

    context_texts: list[str] = []
    for project in _as_list(info.get("du_an")):
        if not isinstance(project, dict):
            continue

        _add_skills(
            project.get("cong_nghe_su_dung"),
            WEIGHTS["cong_nghe_su_dung"], scores, names,
        )

        description = _clean_skill(project.get("mo_ta"))
        if description:
            context_texts.append(description)

    for experience in _as_list(info.get("kinh_nghiem")):
        if not isinstance(experience, dict):
            continue

        description = _clean_skill(experience.get("mo_ta_cong_viec"))
        if description:
            context_texts.append(description)

    for skill_key, skill_name in names.items():
        for context in context_texts:
            if _contains_skill(skill_name, context):
                scores[skill_key] += 4.0

    ranked_keys = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [names[key] for key in ranked_keys[:top_n]]

