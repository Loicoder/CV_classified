from collections import Counter, defaultdict
from typing import Any
import json


ROLES = (
    "Developer",
    "Business_Analyst",
    "Quality_Assurance",
    "UIUX_Designer",
)


def _get_info(record: dict) -> dict:
    if not isinstance(record, dict):
        return {}

    if isinstance(record.get("information"), dict):
        return record["information"]

    return record


def _clean_skill(skill: Any) -> str | None:
    if not isinstance(skill, str):
        return None

    skill = " ".join(skill.split())
    return skill if skill else None


def _get_cv_skills(record: dict) -> dict[str, str]:
    info = _get_info(record)
    skills = {}

    def add_skill(value):
        skill = _clean_skill(value)
        if skill:
            skills.setdefault(skill.casefold(), skill)

    for skill in info.get("ngon_ngu_lap_trinh", []):
        add_skill(skill)

    for skill in info.get("ky_nang", []):
        add_skill(skill)

    for project in info.get("du_an", []):
        if not isinstance(project, dict):
            continue
        for skill in project.get("cong_nghe_su_dung", []):
            add_skill(skill)

    # Bao gồm kỹ năng khác nếu extracted có trường này.
    for skill in info.get("ky_nang_khac", []):
        add_skill(skill)

    return skills


def build_role_profiles(training_data: list[dict]) -> dict:
    role_cv_counts = Counter()
    role_skill_counts = defaultdict(Counter)
    display_names = {}

    for record in training_data:
        if not isinstance(record, dict):
            continue

        role = record.get("label")
        if role not in ROLES:
            continue

        role_cv_counts[role] += 1
        cv_skills = _get_cv_skills(record)

        for skill_key, skill_name in cv_skills.items():
            role_skill_counts[role][skill_key] += 1
            display_names.setdefault(skill_key, skill_name)

    total_cv_count = sum(role_cv_counts.values())
    global_skill_counts = Counter()

    for counts in role_skill_counts.values():
        global_skill_counts.update(counts)

    profiles = {}

    for role in ROLES:
        role_total = role_cv_counts[role]
        ranked_skills = []

        if role_total == 0:
            profiles[role] = []
            continue

        for skill_key, frequency in role_skill_counts[role].items():
            prevalence = frequency / role_total

            global_prevalence = (
                global_skill_counts[skill_key] / total_cv_count
                if total_cv_count else 0
            )

            lift = (
                prevalence / global_prevalence
                if global_prevalence else 1
            )

            specificity = min(max(lift - 1, 0), 2) / 2
            score = 0.7 * prevalence + 0.3 * specificity

            ranked_skills.append({
                "name": display_names[skill_key],
                "key": skill_key,
                "frequency": frequency,
                "prevalence": prevalence,
                "lift": lift,
                "score": score,
            })

        ranked_skills.sort(
            key=lambda item: item["score"],
            reverse=True
        )
        profiles[role] = ranked_skills

    return profiles

def load_role_profiles(train_json_path: str) -> dict:
    with open(train_json_path, "r", encoding="utf-8") as file:
        training_data = json.load(file)

    return build_role_profiles(training_data)

def recommend_missing_skills(
    extracted: dict,
    predicted_role: str,
    role_profiles: dict,
    top_n: int = 5,
) -> list[str]:
    if predicted_role not in ROLES:
        raise ValueError(
            f"Vị trí không hợp lệ: {predicted_role}. "
            f"Các nhãn hợp lệ: {', '.join(ROLES)}"
        )

    if top_n <= 0:
        return []

    candidate_skills = _get_cv_skills(extracted)
    candidate_skill_keys = set(candidate_skills.keys())

    recommendations = []

    for item in role_profiles.get(predicted_role, []):
        if item["key"] in candidate_skill_keys:
            continue

        if item["prevalence"] < 0.05:
            continue

        recommendations.append(item["name"])

        if len(recommendations) >= top_n:
            break

    return recommendations


