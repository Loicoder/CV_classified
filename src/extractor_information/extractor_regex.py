from __future__ import annotations
import importlib
import inspect
import re
import sys
import types
import unicodedata
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent

_FIELD_DIR_CANDIDATES = (
    ROOT_DIR / "fields extract",
    ROOT_DIR / "fields_extract",
    ROOT_DIR / "extractors",
)
FIELDS_DIR = next((path for path in _FIELD_DIR_CANDIDATES if path.is_dir()), _FIELD_DIR_CANDIDATES[0])
_FIELD_PACKAGE_NAME = "_cv_field_extractors"

EXTRACTED_INFO_STRUCTURE: dict[str, Any] = {
    "information": {
        "thong_tin_ca_nhan": {
            "ho_ten": "",
            "email": "",
            "so_dien_thoai": "",
        },
        "hoc_van": [
            {
                "truong": "",
                "chuyen_nganh": "",
                "bang_cap": "",
                "nam_tot_nghiep": None,
            }
        ],
        "ngon_ngu_lap_trinh": [],
        "ky_nang": [],
        "ky_nang_khac": [],
        "chung_chi": [
            {
                "ten_chung_chi": "",
                "to_chuc_cap": "",
                "nam_cap": None,
            }
        ],
        "kinh_nghiem": [
            {
                "cong_ty": "",
                "chuc_danh": "",
                "thoi_gian_bat_dau": "",
                "thoi_gian_ket_thuc": "",
                "mo_ta_cong_viec": "",
            }
        ],
        "du_an": [
            {
                "ten_du_an": "",
                "vai_tro": "",
                "cong_nghe_su_dung": [],
                "mo_ta": "",
            }
        ],
    },
    "label": "",
}


def _empty_information() -> dict[str, Any]:
    """Create a fresh information dict without sharing mutable schema values."""
    schema = EXTRACTED_INFO_STRUCTURE["information"]
    return {
        "thong_tin_ca_nhan": dict(schema["thong_tin_ca_nhan"]),
        "hoc_van": [],
        "ngon_ngu_lap_trinh": [],
        "ky_nang": [],
        "ky_nang_khac": [],
        "chung_chi": [],
        "kinh_nghiem": [],
        "du_an": [],
    }


def _load_field_package() -> None:
    if not FIELDS_DIR.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục chứa các extractor: {FIELDS_DIR}\n"
            "Hãy đặt các file field extractor trong thư mục 'fields extract', "
            "'fields_extract' hoặc 'extractors' cùng cấp với extractor_regex.py."
        )

    package = sys.modules.get(_FIELD_PACKAGE_NAME)
    if package is None:
        package = types.ModuleType(_FIELD_PACKAGE_NAME)
        package.__path__ = [str(FIELDS_DIR)]  
        package.__package__ = _FIELD_PACKAGE_NAME
        sys.modules[_FIELD_PACKAGE_NAME] = package
    else:
        package.__path__ = [str(FIELDS_DIR)] 

    common_name = f"{_FIELD_PACKAGE_NAME}.common"
    if common_name not in sys.modules and not (FIELDS_DIR / "common.py").is_file():
        common = types.ModuleType(common_name)

        def normalize_unicode(text: str) -> str:
            if not text:
                return ""
            return unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n").replace("\r", "\n")

        def normalize_for_match(text: str) -> str:
            value = unicodedata.normalize("NFD", normalize_unicode(text))
            value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
            return re.sub(r"\s+", " ", value).strip().lower()

        def clean_value(value: str) -> str:
            value = normalize_unicode(value).strip()
            value = re.sub(r"^\s*(?:[-*•▪◦●✓✔➢➤]|\d{1,3}[.)])\s*", "", value)
            value = re.sub(r"\s+", " ", value)
            value = re.sub(r"\s*[|•·]\s*$", "", value)
            value = re.sub(r"\b(?:page|trang)\s*[:#-]?\s*\d+\b", "", value, flags=re.IGNORECASE)
            return value.strip(" \t\n:;,-|•·")

        def nonempty_lines(text: str) -> list[str]:
            return [clean_value(line) for line in normalize_unicode(text).split("\n") if clean_value(line)]

        def split_paragraphs(text: str) -> list[str]:
            if not text:
                return []
            return [part.strip() for part in re.split(r"\n\s*\n+", normalize_unicode(text).strip()) if part.strip()]

        def split_inline_items(text: str) -> list[str]:
            if not text:
                return []
            parts = re.split(r"\s*(?:,|;|\||•|·|\u2022)\s*", clean_value(text))
            return [clean_value(part) for part in parts if clean_value(part)]

        def dedupe_preserve_order(values):
            output: list[str] = []
            seen: set[str] = set()
            for value in values:
                value = clean_value(value)
                key = normalize_for_match(value)
                if value and key and key not in seen:
                    seen.add(key)
                    output.append(value)
            return output

        def find_labeled_value(text: str, labels) -> str:
            label_pattern = "|".join(sorted((re.escape(x) for x in labels), key=len, reverse=True))
            match = re.search(rf"(?im)^\s*(?:{label_pattern})\s*[:：=-]\s*(.+?)\s*$", text or "")
            return clean_value(match.group(1)) if match else ""

        def contains_year(text: str) -> bool:
            return bool(re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", text or ""))

        common.normalize_unicode = normalize_unicode
        common.normalize_for_match = normalize_for_match
        common.clean_value = clean_value
        common.nonempty_lines = nonempty_lines
        common.split_paragraphs = split_paragraphs
        common.split_inline_items = split_inline_items
        common.dedupe_preserve_order = dedupe_preserve_order
        common.find_labeled_value = find_labeled_value
        common.contains_year = contains_year
        sys.modules[common_name] = common


def _import_field_module(module_name: str):
    _load_field_package()
    try:
        return importlib.import_module(f"{_FIELD_PACKAGE_NAME}.{module_name}")
    except ModuleNotFoundError as exc:
        expected = FIELDS_DIR / f"{module_name}.py"
        if not expected.is_file():
            raise FileNotFoundError(
                f"Không tìm thấy file {expected.name} trong {FIELDS_DIR}."
            ) from exc
        raise


def _get_required_function(module_name: str, function_name: str):
    module = _import_field_module(module_name)
    function = getattr(module, function_name, None)
    if not callable(function):
        raise AttributeError(
            f"File {module_name}.py cần có hàm {function_name}()."
        )
    return function


def _as_text(value: Any) -> str:
    """Convert common section result types into text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple)):
        return "\n".join(str(item) for item in value if item is not None)
    if isinstance(value, dict):
        for key in ("text", "content", "raw_text", "section_text"):
            if key in value:
                return _as_text(value[key])
    return str(value)


def _normalize_section_result(result: Any) -> dict[str, str]:
    """Normalize splitter results to {section_name: section_text}."""
    # A few splitters return (sections, metadata) instead of sections directly.
    if isinstance(result, tuple):
        dict_result = next((item for item in result if isinstance(item, dict)), None)
        if dict_result is not None:
            result = dict_result

    if isinstance(result, dict):
        if isinstance(result.get("sections"), dict):
            result = result["sections"]
        return {str(key): _as_text(value) for key, value in result.items()}

    # Also support list results such as [{"name": "education", "text": "..."}].
    if isinstance(result, list):
        sections: dict[str, str] = {}
        for item in result:
            if not isinstance(item, dict):
                continue
            name = item.get("name") or item.get("section") or item.get("title") or item.get("key")
            content = item.get("text") or item.get("content") or item.get("raw_text") or ""
            if name:
                sections[str(name)] = _as_text(content)
        if sections:
            return sections

    raise TypeError(
        "section_splitter phải trả về dict {ten_section: noi_dung}, "
        "hoặc list các dict có name/section và text/content."
    )


def _resolve_callable(module: Any, candidates: tuple[str, ...]):
    for name in candidates:
        function = getattr(module, name, None)
        if callable(function):
            return function
    return None


def _run_cleaner(raw_text: str) -> str:
    """Use preprocessing.clean_text() if available; otherwise keep input text."""
    try:
        preprocessing = importlib.import_module(
            ".preprocessing",
            package=__package__)
    except ModuleNotFoundError:
        return raw_text

    cleaner = _resolve_callable(
        preprocessing,
        ("clean_text", "preprocess_text", "clean_cv_text", "preprocess_cv", "clean_cv", "preprocess"),
    )
    if cleaner is None:
        return raw_text

    cleaned = cleaner(raw_text)
    return _as_text(cleaned)


def _call_splitter(splitter, cleaned_text: str, detected_sections: Any = None):
    """Call a splitter with one or two positional arguments as its signature needs."""
    try:
        signature = inspect.signature(splitter)
        positional = [
            parameter for parameter in signature.parameters.values()
            if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD)
        ]
        required = [parameter for parameter in positional if parameter.default is parameter.empty]
    except (TypeError, ValueError):
        positional, required = [], []

    if len(required) >= 2:
        return splitter(cleaned_text, detected_sections)
    return splitter(cleaned_text)


def _split_cv_sections(cleaned_text: str) -> dict[str, str]:
    """Run section_detection.py (when applicable) and section_splitter.py."""
    try:
        detection_module = importlib.import_module(
            ".section_detection",
            package=__package__
        )
    except ModuleNotFoundError:
        detection_module = None

    detected = None
    if detection_module is not None:
        detector = _resolve_callable(
            detection_module,
            (
                "detect_sections",
                "detect_section_headers",
                "find_section_headers",
                "detect_section_boundaries",
                "detect_section_positions",
                "get_section_boundaries",
                "find_sections",
                "detect_headings",
                "detect_section",
            ),
        )
        if detector is not None:
            detected = detector(cleaned_text)

    try:

        splitter_module = importlib.import_module(
            ".section_splitter",
            package=__package__
        )

    except ModuleNotFoundError as exc:
        print(f"Module bị thiếu: {exc.name}")
        print(f"Lỗi chi tiết: {exc}")

        raise

    splitter = _resolve_callable(
        splitter_module,
        (
            "split_sections",
            "split_cv_sections",
            "split_text_into_sections",
            "split_cv_into_sections",
            "split_cv_by_sections",
            "split_by_sections",
            "extract_sections",
            "split_cv",
        ),
    )
    if splitter is None:
        raise AttributeError(
            "section_splitter.py cần có một trong các hàm: "
            "split_sections(), split_cv_sections(), split_text_into_sections(), "
            "split_cv_into_sections(), split_by_sections()."
        )

    result = _call_splitter(splitter, cleaned_text, detected)
    return _normalize_section_result(result)


def _section(sections: dict[str, str], *names: str) -> str:
    """Find a section using Vietnamese/English aliases, ignoring accents/case."""
    def normalize_key(value: str) -> str:
        value = unicodedata.normalize("NFD", str(value))
        value = "".join(ch for ch in value if unicodedata.category(ch) != "Mn")
        value = value.lower().strip()
        value = re.sub(r"[^a-z0-9]+", "_", value).strip("_")
        return value

    normalized_sections = {normalize_key(key): _as_text(value) for key, value in sections.items()}
    for name in names:
        key = normalize_key(name)
        if key in normalized_sections:
            return normalized_sections[key]
    return ""

def extract_information(raw_text: str, sections: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(raw_text, str):
        raise TypeError("raw_text phải là str. Hãy truyền văn bản đã đọc từ PDF/DOCX.")

    cleaned_text = _run_cleaner(raw_text)
    section_texts = _normalize_section_result(sections) if sections is not None else _split_cv_sections(cleaned_text)

    information = _empty_information()

    # Personal details are searched across the whole CV because name, email,
    # and phone number are usually placed in the header, not in a named section.
    personal_info_fn = _get_required_function(
        "personal_information_extraction", "extract_personal_info"
    )
    personal_info = personal_info_fn(cleaned_text) or {}
    information["thong_tin_ca_nhan"] = {
        "ho_ten": personal_info.get("ho_ten", "") or "",
        "email": personal_info.get("email", "") or "",
        "so_dien_thoai": personal_info.get("so_dien_thoai", "") or "",
    }

    education_fn = _get_required_function("education_extraction", "extract_education")
    information["hoc_van"] = education_fn(
        _section(section_texts, "hoc_van", "education", "academic background", "educational background")
    ) or []

    programming_fn = _get_required_function(
        "coding_language_extraction", "extract_programming_languages"
    )
    information["ngon_ngu_lap_trinh"] = programming_fn(
        _section(section_texts, "programming languages", "programming language", "languages")
    ) or []

    skills_fn = _get_required_function("skills_extraction", "extract_skills")
    skills = skills_fn(
        technical_section_text=_section(
            section_texts, "ky_nang", "skills", "technical skills", "professional skills"
        ),
        other_section_text=_section(
            section_texts, "ky_nang_khac", "other skills", "soft skills", "personal skills"
        ),
        full_text=cleaned_text,
    ) or {}
    information["ky_nang"] = skills.get("ky_nang", []) or []
    information["ky_nang_khac"] = skills.get("ky_nang_khac", []) or []

    certificates_fn = _get_required_function("certificate_extraction", "extract_certificates")
    information["chung_chi"] = certificates_fn(
        _section(section_texts, "chung_chi", "certificates", "certifications", "certificate")
    ) or []

    experience_fn = _get_required_function("experience_extraction", "extract_experience")
    information["kinh_nghiem"] = experience_fn(
        _section(
            section_texts,
            "kinh_nghiem",
            "work experience",
            "working experience",
            "professional experience",
            "employment history",
            "experience",
        )
    ) or []

    projects_fn = _get_required_function("project_extraction", "extract_projects")
    information["du_an"] = projects_fn(
        _section(section_texts, "du_an", "projects", "project", "personal projects")
    ) or []

    return information


def extract_cv(
    raw_text: str,
    label: str = "",
    sections: dict[str, Any] | None = None,
) -> dict[str, Any]:

    return {
        "information": extract_information(raw_text, sections=sections),
        "label": label or "",
    }
