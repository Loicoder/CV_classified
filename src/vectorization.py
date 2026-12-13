import json
import re
import unicodedata
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

DATA_SET_NAME = {
    "train.json",
    "evaluation.json",
    "test.json"
}

ROOT_PROJECT = Path(__file__).resolve().parent.parent
PROCESSED_DATA = ROOT_PROJECT / "processed_data"

CURRENT_DATE_VALUES = {
    "current",
    "currently",
    "hien tai",
    "hien tai nay",
    "now",
    "nay",
    "present",
}

ROLE_KEYWORDS = {
    "Developer": (
        "developer",
        "software engineer",
        "programmer",
        "lap trinh vien",
        "front end developer",
        "frontend developer",
        "back end developer",
        "backend developer",
        "full stack developer",
        "fullstack developer",
        "mobile developer",
        "web developer",
    ),
    "Quality_Assurance": (
        "quality assurance",
        "quality control",
        "qa",
        "qc engineer",
        "software tester",
        "tester",
        "test analyst",
        "test engineer",
        "automation test",
        "manual test",
        "kiem thu",
    ),
    "Business_Analyst": (
        "business analyst",
        "business system analyst",
        "business process analyst",
        "business operations analyst",
        "system analyst",
        "product analyst",
        "product owner",
        "erp consultant",
        "nghiep vu",
    ),
    "UIUX_Designer": (
        "ui ux",
        "ux ui",
        "ui designer",
        "ux designer",
        "product designer",
        "visual designer",
        "web designer",
        "interaction designer",
        "ux researcher",
        "user experience designer",
        "user interface designer",
        "thiet ke giao dien",
        "thiet ke trai nghiem nguoi dung",
    ),
}


def _normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFD", value.casefold())
    value = "".join(
        character
        for character in value
        if unicodedata.category(character) != "Mn"
    )
    value = value.replace("đ", "d")
    return re.sub(r"[^a-z0-9]+", " ", value).strip()


def is_current_date(value: str) -> bool:
    if not isinstance(value, str):
        return False
    return _normalize_text(value) in CURRENT_DATE_VALUES


def _month_index(year: int, month: int) -> int:
    return year * 12 + month


def read_json(file_path: Path):
    if file_path.exists():
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data
    else:
        print(f"[ERR] Cannot find {file_path.name} in the directory")
        return None

################################ Tính kinh nghiệm theo tháng ################################
def date_from_string(string_date):
    if not isinstance(string_date, str) or not string_date.strip():
        return None

    value = string_date.strip().replace(".", "")
    if is_current_date(value):
        now = datetime.now()
        return _month_index(now.year, now.month)
    if re.fullmatch(r"(?:19|20)\d{2}-", value):
        value = value[:-1]

    for date_format in (
        "%Y-%m",
        "%Y-%m-%d",
        "%b %Y",
        "%B %Y",
        "%m/%Y",
        "%m-%Y",
        "%Y",
    ):
        try:
            date = datetime.strptime(value, date_format)
        except ValueError:
            continue
        return _month_index(date.year, date.month)

    print(f"[ERR] Cannot get date from string {string_date}")
    return None

def merge_overlap_month(time_list: list):
    if time_list == []:
        return []

    sorted_time_list = sorted(time_list, key=lambda x: x[0])

    merged = [sorted_time_list[0]]

    for start, end in sorted_time_list[1:]:
        current_end = merged[-1][1]

        if start <= current_end:
            merged[-1][1] = max(current_end, end)
        else:
            merged.append([start, end])

    return merged

def cal_experience_by_month(cv):
    time_list = []
    cv_exp = cv["information"]["kinh_nghiem"]

    if cv_exp == []:
        return 0.0
    
    for exp in cv_exp:
        if exp["thoi_gian_bat_dau"] == "" or exp["thoi_gian_ket_thuc"] == "":
            continue

        start = date_from_string(exp["thoi_gian_bat_dau"])
        end = date_from_string(exp["thoi_gian_ket_thuc"])

        if start is not None and end is not None and end >= start:
            time_list.append([start, end])

    if time_list == []:
        return 0

    merged_time_list = merge_overlap_month(time_list)
    total_months = sum(end - start for start, end in merged_time_list)

    return round(total_months / 12, 1)

################################################################################################

########################### Đếm số lượng skill trùng trong tập train ###########################
def get_cv_skills(cv_information: dict)->set:
    if not cv_information:
        return set()

    cv_info = cv_information["information"]   

    cv_skills = []

    cv_skills.extend(cv_info["ngon_ngu_lap_trinh"])
    cv_skills.extend(cv_info["ky_nang"])
    for project in cv_info["du_an"]:
        cv_skills.extend(project["cong_nghe_su_dung"])

    cv_skills = set(cv_skills)

    return cv_skills

def get_cv_skill_groups(cv_information: dict) -> dict:
    if not cv_information:
        return {
            "programming_languages": set(),
            "general_skills": set(),
            "project_technologies": set()
        }

    info = cv_information["information"]

    programming_languages = set(
        info["ngon_ngu_lap_trinh"]
    )

    general_skills = set(
        info["ky_nang"]
    )

    project_technologies = set()

    for project in info["du_an"]:
        project_technologies.update(
            project["cong_nghe_su_dung"]
        )

    return {
        "programming_languages": programming_languages,
        "general_skills": general_skills,
        "project_technologies": project_technologies
    }

def skill_frequency(data_set, rare_ratio: int = 2):
    skill_freq = {}

    for cv in data_set:
        cv_skills = get_cv_skills(cv)

        for skill in cv_skills:
            skill_freq[skill] = skill_freq.get(skill, 0) + 1

    res = {}
    for freq in skill_freq:
        if skill_freq[freq] >= rare_ratio:
            res[freq] = skill_freq[freq]

    res = sorted(res, key=lambda x: res[x])

    return res

def skill_frequency_by_group(
    data_set,
    rare_ratio: int = 2
):
    skill_freq = {
        "programming_languages": {},
        "general_skills": {},
        "project_technologies": {}
    }

    for cv in data_set:

        skill_groups = get_cv_skill_groups(cv)

        for group_name, skills in skill_groups.items():

            for skill in skills:
                skill_freq[group_name][skill] = (
                    skill_freq[group_name].get(skill, 0) + 1
                )

    skill_dict = {}

    for group_name, freq_dict in skill_freq.items():

        skill_dict[group_name] = [
            skill
            for skill, freq in freq_dict.items()
            if freq >= rare_ratio
        ]

        skill_dict[group_name].sort(
            key=lambda skill: freq_dict[skill]
        )

    return skill_dict
################################################################################################

################################## Xây dựng cấu trúc đặc trưng #################################
def build_feature_structure(cv_information: dict, skill_dict: list):
    cv_skills = get_cv_skills(cv_information)
    info = cv_information["information"]
    feature = {}

    # Numeric
    feature["so_nam_kinh_nghiem"] = cal_experience_by_month(cv_information)
    feature["so_luong_skill"] = len(cv_skills)
    feature["so_du_an"] = len(info["du_an"])
    feature["so_cong_ty_da_lam"] = len(info["kinh_nghiem"])

    # Boolean
    feature["co_ngon_ngu_lap_trinh"] = 1 if len(info["ngon_ngu_lap_trinh"]) != 0 else 0
    feature["co_chung_chi"] = 1 if len(info["chung_chi"]) != 0 else 0
    feature["co_du_an"] = 1 if len(info["du_an"]) != 0 else 0
    feature["co_dang_di_lam"] = 1 if any(di_lam["thoi_gian_ket_thuc"] == "hien_tai" \
                                      for di_lam in info["kinh_nghiem"]) else 0

    # Multi-hot
    for skill_name in skill_dict:
        column_name = f"skill_{skill_name}"
        feature[column_name] = 1 if skill_name in cv_skills else 0

    return feature

def build_feature_structure_optimized(cv_information: dict, skill_dict: dict):
    info = cv_information["information"]

    skill_groups = get_cv_skill_groups(cv_information)

    feature = {}

    all_skills = set().union(*skill_groups.values())

    # Numeric

    feature["so_nam_kinh_nghiem"] = (cal_experience_by_month(cv_information))

    feature["so_luong_skill"] = len(all_skills)

    feature["so_du_an"] = len(info["du_an"])

    companies = set()
    unnamed_experiences = 0
    for experience in info["kinh_nghiem"]:
        company = experience.get("cong_ty", "")
        normalized_company = _normalize_text(company) if isinstance(company, str) else ""
        if normalized_company:
            companies.add(normalized_company)
        else:
            unnamed_experiences += 1
    feature["so_cong_ty_da_lam"] = len(companies) + unnamed_experiences

    feature["so_ngon_ngu_lap_trinh"] = len(set(info["ngon_ngu_lap_trinh"]))

    feature["so_ky_nang"] = len(set(info["ky_nang"]))

    project_technologies = set()

    for project in info["du_an"]:
        project_technologies.update(
            project["cong_nghe_su_dung"]
        )

    feature["so_cong_nghe_du_an"] = len(project_technologies)

    feature["so_chung_chi"] = len(info["chung_chi"])
    
    # Boolean
    feature["co_ngon_ngu_lap_trinh"] = int(len(info["ngon_ngu_lap_trinh"]) > 0)

    feature["co_chung_chi"] = int(len(info["chung_chi"]) > 0)

    feature["co_du_an"] = int(len(info["du_an"]) > 0)

    feature["co_dang_di_lam"] = int(any(
        is_current_date(exp.get("thoi_gian_ket_thuc", ""))
        for exp in info["kinh_nghiem"]
    ))

    role_text_parts = []
    for experience in info["kinh_nghiem"]:
        title = experience.get("chuc_danh", "")
        if isinstance(title, str):
            role_text_parts.append(title)
    for project in info["du_an"]:
        role = project.get("vai_tro", "")
        if isinstance(role, str):
            role_text_parts.append(role)
    role_text = f" {_normalize_text(' '.join(role_text_parts))} "

    for role, keywords in ROLE_KEYWORDS.items():
        feature[f"role_signal_{role}"] = int(any(
            f" {_normalize_text(keyword)} " in role_text
            for keyword in keywords
        ))


    # Multi-hot
    for group_name, skills in skill_dict.items():

        cv_skills = skill_groups[group_name]

        for skill_name in skills:

            column_name = f"{group_name}_{skill_name}"

            feature[column_name] = int(
                skill_name in cv_skills
            )

    return feature

def build_feature_table(data_set, skill_dict: list):
    if not data_set:
        return None
     
    feature_list = []

    for cv in data_set:
        feature_list.append(build_feature_structure(cv, skill_dict))

    feature_table = pd.DataFrame(feature_list)

    return feature_table

def build_feature_table_optimized(data_set, skill_dict):

    if not data_set:
        return None

    feature_list = []

    for cv in data_set:

        feature = build_feature_structure_optimized(
            cv,
            skill_dict
        )

        feature_list.append(feature)

    return pd.DataFrame(feature_list)

################################################################################################

########################## Xây dựng tập đặc trưng cho các thuật toán ###########################
def create_feature_for_scaled(train_table, eval_table, test_table):
    scalar = StandardScaler()

    numeric_column = [
        "so_nam_kinh_nghiem", 
        "so_luong_skill", 
        "so_du_an", 
        "so_cong_ty_da_lam",
        "so_ngon_ngu_lap_trinh",
        "so_ky_nang",
        "so_cong_nghe_du_an",
        "so_chung_chi"
    ]
    boolean_column = [col for col in train_table.columns if col not in numeric_column]

    scalar.fit(train_table[numeric_column])

    numeric_train = pd.DataFrame(
        scalar.transform(train_table[numeric_column]),
        columns=numeric_column,
        index=train_table.index
    )

    numeric_eval = pd.DataFrame(
        scalar.transform(eval_table[numeric_column]),
        columns=numeric_column,
        index=eval_table.index
    )

    numeric_test = pd.DataFrame(
        scalar.transform(test_table[numeric_column]),
        columns=numeric_column,
        index=test_table.index 
    )

    feature_train = pd.concat([numeric_train, train_table[boolean_column]], axis=1)
    feature_eval = pd.concat([numeric_eval, eval_table[boolean_column]], axis=1)
    feature_test = pd.concat([numeric_test, test_table[boolean_column]], axis=1)

    return feature_train, feature_eval, feature_test, scalar

def load_dataset(filename: str):
    path = PROCESSED_DATA / filename
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data
    else:
        print(f"[ERR] Cannot find {filename} in the directory")
        return None

def save_features():
    train_dataset = load_dataset("train.json")
    eval_dataset = load_dataset("evaluation.json")
    test_dataset = load_dataset("test.json")

    skill_dict = skill_frequency_by_group(train_dataset)

    train_table = build_feature_table_optimized(train_dataset, skill_dict)
    eval_table = build_feature_table_optimized(eval_dataset, skill_dict)
    test_table = build_feature_table_optimized(test_dataset, skill_dict)

    X_train_scaled, X_eval_scaled, X_test_scaled, scalar = create_feature_for_scaled(train_table, eval_table, test_table)
    X_train_unscaled, X_eval_unscaled, X_test_unscaled = train_table, eval_table, test_table

    Y_train = [cv["label"] for cv in train_dataset]
    Y_eval = [cv["label"] for cv in eval_dataset]
    Y_test = [cv["label"] for cv in test_dataset]

    package = {
        "X_train_scaled": X_train_scaled,
        "X_eval_scaled": X_eval_scaled, 
        "X_test_scaled": X_test_scaled, 
        "X_train_unscaled": X_train_unscaled, 
        "X_eval_unscaled": X_eval_unscaled, 
        "X_test_unscaled": X_test_unscaled,
        "Y_train": Y_train,
        "Y_eval": Y_eval,
        "Y_test": Y_test,
        "skill_dict": skill_dict,
        "scalar": scalar
    }

    output_path = PROCESSED_DATA / "features.pkl"
    joblib.dump(package, output_path)

################################################################################################

if __name__ == "__main__":
    save_features()