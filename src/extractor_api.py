import json
import os
import time
from copy import deepcopy
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, OpenAIError

load_dotenv()
API_KEY = os.getenv("GPT_API_KEY")
MODEL_NAME = os.getenv("GPT_MODEL", "gpt-5.4-nano")

EXTRACTED_INFO_STRUCTURE = {
    "information": {
        "thong_tin_ca_nhan": {
            "ho_ten": "",
            "email": "", 
            "so_dien_thoai": ""
        },
        "hoc_van": [
            {
            "truong": "", 
            "chuyen_nganh": "", 
            "bang_cap": "",
            "nam_tot_nghiep": None
        }],
        "ngon_ngu_lap_trinh": [],
        "ky_nang": [],
        "ky_nang_khac": [],
        "chung_chi": [
            {
            "ten_chung_chi": "", 
            "to_chuc_cap": "", 
            "nam_cap": None
        }],
        "kinh_nghiem": [
            {
            "cong_ty": "", 
            "chuc_danh": "", 
            "thoi_gian_bat_dau": "",
            "thoi_gian_ket_thuc": "", 
            "mo_ta_cong_viec": ""
        }],
        "du_an": [
            {
            "ten_du_an": "", 
            "vai_tro": "", 
            "cong_nghe_su_dung": [],
            "mo_ta": ""
        }]
    },
    "label": ""
}


def generate_prompt() -> str:
    schema = json.dumps(
        deepcopy(EXTRACTED_INFO_STRUCTURE),
        ensure_ascii=False,
        indent=2
    )
    return f"""
    Bạn là hệ thống trích xuất thông tin từ CV. Hãy đọc toàn bộ CV và trả về
    DUY NHẤT một JSON object đúng schema dưới đây. Không giải thích, không
    dùng markdown.

    SCHEMA:
    {schema}

    QUY TẮC:
    - label luôn là chuỗi rỗng "". KHÔNG phân loại CV.
    - Trường chuỗi không tìm thấy: ""; danh sách không có dữ liệu: [];
    trường năm không xác định: null.
    - Không tạo bản ghi rỗng trong các danh sách. Nếu không có học vấn,
    chứng chỉ, kinh nghiệm hoặc dự án thì trả về [].
    - Ngày bắt đầu/kết thúc dùng YYYY-MM nếu xác định được; nếu đang làm
    hiện tại thì thoi_gian_ket_thuc="hien_tai"; không rõ thì "".
    - nam_tot_nghiep và nam_cap là số nguyên hoặc null.
    - ngon_ngu_lap_trinh chỉ gồm ngôn ngữ lập trình thực sự (Python, Java,
    JavaScript, C#, PHP, Kotlin, Swift, Go, C++...). Không đưa framework,
    công cụ hoặc SQL vào đây.
    - ky_nang gồm công nghệ, framework, công cụ, phương pháp và kỹ năng
    chuyên môn (React, Figma, Selenium, BPMN, SQL Server...).
    - ky_nang_khac chỉ gồm kỹ năng mềm và ngoại ngữ.
    - Không lặp một kỹ năng ở nhiều nhóm.
    - kinh_nghiem.chuc_danh là chức danh tại công ty; du_an.vai_tro là vai
    trò trong dự án. Nếu có cả thông tin công ty và dự án, trích xuất cả hai.
    - Giữ nguyên ngôn ngữ nội dung CV. Không dịch.
    - Chỉ trích xuất thông tin có căn cứ, tuyệt đối không bịa hoặc suy đoán.
    - Đảm bảo đầy đủ tất cả key trong schema.
    """


def _normalize_result(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise ValueError("Kết quả GPT không phải JSON object.")

    result = deepcopy(EXTRACTED_INFO_STRUCTURE)
    info = data.get("information", {})
    if not isinstance(info, dict):
        info = {}

    personal = info.get("thong_tin_ca_nhan", {})
    if not isinstance(personal, dict):
        personal = {}
    result["information"]["thong_tin_ca_nhan"] = {
        key: str(personal.get(key) or "")
        for key in ("ho_ten", "email", "so_dien_thoai")
    }

    for key in ("ngon_ngu_lap_trinh", "ky_nang", "ky_nang_khac"):
        values = info.get(key, [])
        if not isinstance(values, list):
            values = []
        result["information"][key] = [
            str(x).strip() for x in values
            if x is not None and str(x).strip()
        ]

    schemas = {
        "hoc_van": {
            "truong": "", "chuyen_nganh": "", "bang_cap": "",
            "nam_tot_nghiep": None
        },
        "chung_chi": {
            "ten_chung_chi": "", "to_chuc_cap": "", "nam_cap": None
        },
        "kinh_nghiem": {
            "cong_ty": "", "chuc_danh": "", "thoi_gian_bat_dau": "",
            "thoi_gian_ket_thuc": "", "mo_ta_cong_viec": ""
        },
        "du_an": {
            "ten_du_an": "", "vai_tro": "", "cong_nghe_su_dung": [],
            "mo_ta": ""
        }
    }

    for field, template in schemas.items():
        values = info.get(field, [])
        if not isinstance(values, list):
            values = []
        cleaned_values = []
        for item in values:
            if not isinstance(item, dict):
                continue
            cleaned = {}
            for key, default in template.items():
                value = item.get(key, default)
                if key in ("nam_tot_nghiep", "nam_cap"):
                    cleaned[key] = (
                        value if isinstance(value, int)
                        and not isinstance(value, bool) else None
                    )
                elif key == "cong_nghe_su_dung":
                    cleaned[key] = (
                        [str(x).strip() for x in value
                         if x is not None and str(x).strip()]
                        if isinstance(value, list) else []
                    )
                else:
                    cleaned[key] = str(value).strip() if value is not None else ""
            if any(v not in ("", None, []) for v in cleaned.values()):
                cleaned_values.append(cleaned)
        result["information"][field] = cleaned_values

    result["label"] = ""
    return result


def extract_cv_api(
    raw_text: str,
    client: OpenAI | None = None,
    model: str = MODEL_NAME,
    retries: int = 3,
    retry_delay: float = 2.0
) -> dict[str, Any]:
    if not raw_text or not raw_text.strip():
        raise ValueError("Nội dung CV rỗng.")

    if client is None:
        if not API_KEY:
            raise RuntimeError(
                "Không tìm thấy GPT_API_KEY. Hãy khai báo trong file .env."
            )
        client = OpenAI(api_key=API_KEY)

    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": generate_prompt()},
                    {"role": "user", "content": raw_text}
                ],
                response_format={"type": "json_object"},
                temperature=0
            )
            raw_json = response.choices[0].message.content
            if not raw_json:
                raise ValueError("GPT trả về nội dung rỗng.")
            return _normalize_result(json.loads(raw_json))
        except (OpenAIError, json.JSONDecodeError, ValueError) as exc:
            last_error = exc
            print(f"[WARN] API attempt {attempt}/{retries}: {exc}")
            if attempt < retries:
                time.sleep(retry_delay)

    raise RuntimeError(
        f"Không thể trích xuất CV sau {retries} lần thử: {last_error}"
    )
