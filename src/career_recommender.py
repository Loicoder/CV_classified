from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = ROOT / "processed_data"

VALID_ROLES = {
    "Developer",
    "Business_Analyst",
    "Quality_Assurance",
    "UIUX_Designer",
}

VALID_PATH_TYPES = {"specialization", "transition"}

PROGRAMMING_SKILLS = {
    "c", "c++", "c#", "java", "javascript", "typescript", "python",
    "php", "ruby", "go", "golang", "kotlin", "swift", "dart", "rust",
}

with open(PROCESSED_DATA_DIR / "skill_mapping.json", "r", encoding="utf-8") as f:
    SKILL_ALIASES = json.load(f)

def _normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold().strip()
    value = value.replace("&", " and ")
    value = re.sub(r"[\s_-]+", " ", value)
    return value.strip()


def _canonical_skill(value: str) -> str:
    normalized = _normalize_text(value)
    return SKILL_ALIASES.get(normalized, normalized)


def _normalize_role(role: str) -> str:
    key = _normalize_text(role).replace(" ", "")
    aliases = {
        "developer": "Developer",
        "businessanalyst": "Business_Analyst",
        "qualityassurance": "Quality_Assurance",
        "uiuxdesigner": "UIUX_Designer",
        "ui/uxdesigner": "UIUX_Designer",
    }
    return aliases.get(key, role)


def _get_info(extracted: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(extracted, dict):
        return {}

    value = extracted.get("information")
    if isinstance(value, dict):
        return value

    return extracted


def _as_items(value: Any) -> Iterable[Any]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple, set)):
        return value
    return []


def _skill_text(value: Any) -> str | None:
    if isinstance(value, str):
        cleaned = " ".join(value.split())
        return cleaned or None

    if isinstance(value, dict):
        for key in ("name", "ten", "ten_ky_nang", "skill", "ky_nang", "value"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return " ".join(candidate.split())

    return None


def extract_candidate_skills(extracted: dict[str, Any]) -> list[str]:

    info = _get_info(extracted)
    collected: dict[str, str] = {}

    def add(value: Any) -> None:
        skill = _skill_text(value)
        if not skill:
            return
        key = _canonical_skill(skill)
        if key:
            collected.setdefault(key, skill.strip())

    for field in ("ngon_ngu_lap_trinh", "ky_nang", "ky_nang_khac"):
        for skill in _as_items(info.get(field)):
            add(skill)

    projects = info.get("du_an", [])
    if isinstance(projects, dict):
        projects = [projects]

    for project in _as_items(projects):
        if not isinstance(project, dict):
            continue
        for skill in _as_items(project.get("cong_nghe_su_dung")):
            add(skill)
    return sorted(collected.values(), key=str.casefold)


def load_career_paths(json_path: str | Path) -> list[dict[str, Any]]:

    path = Path(json_path)
    if not path.is_file():
        raise FileNotFoundError(f"Không tìm thấy file career paths: {path}")

    with path.open("r", encoding="utf-8-sig") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError(
            "career_paths.json phải là một list hoặc object chứa key 'career_paths'."
        )

    required_fields = (
        "source_roles", "target_role", "type", "required_skills", "bonus_skills"
    )

    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Phần tử thứ {index} trong career_paths không phải object.")

        missing = [field for field in required_fields if field not in item]
        if missing:
            raise ValueError(
                f"Career path ở vị trí {index} thiếu trường: {', '.join(missing)}"
            )

        if item["type"] not in VALID_PATH_TYPES:
            raise ValueError(
                f"Career path '{item.get('id', index)}' có type không hợp lệ: {item['type']}"
            )

        if not isinstance(item["source_roles"], list):
            raise ValueError(f"source_roles của career path '{item.get('id', index)}' phải là list.")

        for field in ("required_skills", "bonus_skills"):
            if not isinstance(item[field], list):
                raise ValueError(f"{field} của career path '{item.get('id', index)}' phải là list.")

    return data


def _candidate_match_keys(candidate_skill: str) -> set[str]:
    key = _canonical_skill(candidate_skill)
    keys = {key}
    if key in PROGRAMMING_SKILLS:
        keys.add("programming")
    return keys


def _is_skill_present(required_skill: str, candidate_keys: set[str]) -> bool:
    target = _canonical_skill(required_skill)
    return target in candidate_keys


def _score_path(
    path: dict[str, Any],
    candidate_skills: list[str],
    required_weight: float,
    bonus_weight: float,
) -> dict[str, Any]:
    candidate_keys: set[str] = set()
    for skill in candidate_skills:
        candidate_keys.update(_candidate_match_keys(skill))

    required = list(dict.fromkeys(
        skill.strip() for skill in path.get("required_skills", [])
        if isinstance(skill, str) and skill.strip()
    ))
    bonus = list(dict.fromkeys(
        skill.strip() for skill in path.get("bonus_skills", [])
        if isinstance(skill, str) and skill.strip()
    ))

    matched_required = [s for s in required if _is_skill_present(s, candidate_keys)]
    missing_required = [s for s in required if s not in matched_required]
    matched_bonus = [s for s in bonus if _is_skill_present(s, candidate_keys)]
    missing_bonus = [s for s in bonus if s not in matched_bonus]

    required_ratio = len(matched_required) / len(required) if required else 0.0
    bonus_ratio = len(matched_bonus) / len(bonus) if bonus else 0.0

    active_weights: list[tuple[float, float]] = []
    if required:
        active_weights.append((required_weight, required_ratio))
    if bonus:
        active_weights.append((bonus_weight, bonus_ratio))

    weight_total = sum(weight for weight, _ in active_weights)
    score = (
        sum(weight * ratio for weight, ratio in active_weights) / weight_total
        if weight_total else 0.0
    )

    missing_skills = list(dict.fromkeys(missing_required + missing_bonus))

    return {
        "id": path.get("id"),
        "target_role": path.get("target_role", ""),
        "type": path.get("type", ""),
        "score": round(score, 4),
        "score_percent": round(score * 100, 2),
        "required_match_ratio": round(required_ratio, 4),
        "bonus_match_ratio": round(bonus_ratio, 4),
        "matched_required_skills": matched_required,
        "missing_required_skills": missing_required,
        "matched_bonus_skills": matched_bonus,
        "missing_bonus_skills": missing_bonus,
        "missing_skills": missing_skills,
        "description": path.get("description", ""),
        "responsibilities": path.get("responsibilities", []),
        "learning_path": path.get("learning_path", []),
        "portfolio_projects": path.get("portfolio_projects", []),
    }


def recommend_career_paths(
    extracted: dict[str, Any],
    predicted_role: str,
    career_paths: list[dict[str, Any]],
    top_n: int = 3,
    required_weight: float = 0.7,
    bonus_weight: float = 0.3,
    min_score: float = 0.0,
    include_zero_match: bool = False,
) -> dict[str, Any]:
    if top_n < 1:
        raise ValueError("top_n phải lớn hơn hoặc bằng 1.")
    if required_weight < 0 or bonus_weight < 0 or required_weight + bonus_weight <= 0:
        raise ValueError("required_weight và bonus_weight phải không âm, tổng phải lớn hơn 0.")
    if not 0 <= min_score <= 1:
        raise ValueError("min_score phải nằm trong khoảng 0 đến 1.")
    role = _normalize_role(predicted_role)
    if role not in VALID_ROLES:
        raise ValueError(
            f"predicted_role không hợp lệ: {predicted_role}. "
            f"Các nhãn hợp lệ: {', '.join(sorted(VALID_ROLES))}"
        )

    candidate_skills = extract_candidate_skills(extracted)
    candidate_keys: set[str] = set()
    for skill in candidate_skills:
        candidate_keys.update(_candidate_match_keys(skill))

    grouped: dict[str, list[dict[str, Any]]] = {
        "specialization": [],
        "transition": [],
    }

    for path in career_paths:
        if not isinstance(path, dict):
            continue

        source_roles = path.get("source_roles", [])
        if not isinstance(source_roles, list):
            continue

        normalized_sources = {_normalize_role(r) for r in source_roles if isinstance(r, str)}
        if role not in normalized_sources:
            continue

        path_type = path.get("type")
        if path_type not in grouped:
            continue

        result = _score_path(path, candidate_skills, required_weight, bonus_weight)
        has_match = bool(
            result["matched_required_skills"] or result["matched_bonus_skills"]
        )

        if result["score"] < min_score:
            continue
        if not include_zero_match and not has_match:
            continue

        grouped[path_type].append(result)

    for path_type in grouped:
        grouped[path_type].sort(
            key=lambda item: (
                item["score"],
                len(item["matched_required_skills"]),
                len(item["matched_bonus_skills"]),
                item["target_role"].casefold(),
            ),
            reverse=True,
        )
        grouped[path_type] = grouped[path_type][:top_n]

    return grouped