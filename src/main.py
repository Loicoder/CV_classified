import argparse
import json
from pathlib import Path
import numpy as np
from career_recommender import recommend_career_paths
import joblib
import pandas as pd

from reader import CVReader
from vectorization import build_feature_structure_optimized
from extractor_api import extract_cv_api
from extractor_information.extractor_regex import extract_cv
from models.softmax_regression import SoftmaxRegression
from skill_analyzer import get_top_skills
from skill_recommender import load_role_profiles, recommend_missing_skills


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DATA_DIR = PROJECT_ROOT / "processed_data"
DEFAULT_FEATURE_PATH = PROCESSED_DATA_DIR / "features.pkl"
DEFAULT_TRAIN_DATA_PATH = PROCESSED_DATA_DIR / "train.json"
NUMERIC_COLUMNS = [
    "so_nam_kinh_nghiem", 
    "so_luong_skill", 
    "so_du_an", 
    "so_cong_ty_da_lam",
    "so_ngon_ngu_lap_trinh",
    "so_ky_nang",
    "so_cong_nghe_du_an",
    "so_chung_chi"
]


def read_cv_text(cv_path: Path) -> str:
    if not cv_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy CV: {cv_path}")
    reader = CVReader(ocr_lang="vie+eng", min_chars_for_valid_pdf_text=10)
    text = reader.read(cv_path)
    if not text or not text.strip():
        raise ValueError(f"Không đọc được nội dung CV: {cv_path.name}")
    return text


def load_features(feature_path: Path) -> dict:
    if not feature_path.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy {feature_path}. Hãy chạy vectorization.py trước."
        )
    return joblib.load(feature_path)


def create_input_features(
    extracted_data: dict,
    package: dict,
    scaled: bool = False
) -> pd.DataFrame:

    feature_dict = build_feature_structure_optimized(
        extracted_data,
        package["skill_dict"]
    )
    
    reference = package["X_train_unscaled"]
    X = pd.DataFrame([feature_dict]).reindex(
        columns=reference.columns,
        fill_value=0
    )

    if not scaled:
        return X

    scaler = package.get("scalar")
    if scaler is None:
        raise ValueError("features.pkl không chứa scalar.")

    scaled_numeric = pd.DataFrame(
        scaler.transform(X[NUMERIC_COLUMNS]),
        columns=NUMERIC_COLUMNS,
        index=X.index
    )
    other_columns = [c for c in X.columns if c not in NUMERIC_COLUMNS]
    return pd.concat([scaled_numeric, X[other_columns]], axis=1)

def predict_job_title(extracted: dict, package: dict, model: SoftmaxRegression):
    print("[5] Dự đoán...")
    X = create_input_features(extracted, package, scaled=True)
    prediction = model.predict(X.to_numpy())
    predicted_label = prediction[0]
    return predicted_label


def predict_cv(cv_path: Path, feature_path: Path = DEFAULT_FEATURE_PATH, train_dataset_path: Path = DEFAULT_TRAIN_DATA_PATH):
    print("[1] Đọc CV...")
    raw_text = read_cv_text(cv_path)

    print("[2] Trích xuất thông tin...")
    # extracted = extract_cv_api(raw_text)
    extracted = extract_cv(raw_text) 
    extracted["label"] = ""  

    print("[3] Nạp feature package...")
    package = load_features(feature_path)

    print("[4] Huấn luyện mô hình...")
    model = SoftmaxRegression()

    X_train = package["X_train_scaled"]
    y_train = package["Y_train"]

    if hasattr(X_train, "to_numpy"):
        X_train = X_train.to_numpy()
    else:
        X_train = np.asarray(X_train)

    y_train = np.asarray(y_train)

    model.fit(X_train, y_train)

    # Dự đoán nhãn nghề nghiệp
    predicted_label = predict_job_title(extracted, package, model)
    extracted["label"] = predicted_label
    
    # Phân tích các kĩ năng nổi bật
    print("[6] Phân tích các kĩ năng nổi bật...")
    top_skills = get_top_skills(extracted, top_n=5)

    # Gợi ý các kĩ năng còn thiếu
    print("[7] Gợi ý các kĩ năng còn thiếu...")
    role_profiles = load_role_profiles(train_dataset_path)
    recommended_skills = recommend_missing_skills(
        extracted,
        predicted_role=predicted_label,
        role_profiles=role_profiles,
        top_n=5
    )

    # Gợi ý hướng phát triển nghề nghiệp
    print("[8] Gợi ý hướng phát triển nghề nghiệp...")
    with open(PROCESSED_DATA_DIR / "career_paths.json", "r", encoding="utf-8") as f:
        career_paths = json.load(f)
    grouped = recommend_career_paths(
        extracted=extracted,
        predicted_role=predicted_label,
        career_paths=career_paths,
        top_n=3,
        required_weight=0.7,
        bonus_weight=0.3,
        min_score=0.0,
        include_zero_match=True
    )
    

    result = {
        "cv_file": cv_path.name,
        "predicted_role": predicted_label,
        "top_skills": top_skills,
        "recommended_skills": recommended_skills,
        "career_paths": grouped
    }
    return result

def parse_args():
    parser = argparse.ArgumentParser(
        description="GPT CV extraction and ML classification"
    )
    parser.add_argument("--cv", type=Path, help="Đường dẫn file CV.")

    parser.add_argument(
        "--features", type=Path, default=DEFAULT_FEATURE_PATH, 
        help="Đường dẫn features.pkl.")
    
    parser.add_argument(
        "--train", type=Path, default=DEFAULT_TRAIN_DATA_PATH,
        help="Đường dẫn file dữ liệu huấn luyện.")
    
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.cv = PROJECT_ROOT / "raw_data" / "unclassified" / args.cv
    try:
        predict_cv(args.cv, args.features, args.train)
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
