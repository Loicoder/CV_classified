from __future__ import annotations
import re
import unicodedata
from typing import Optional

SECTION_ALIASES = {
    "thong_tin_ca_nhan": [
        "PERSONAL DETAILS",
        "PERSONAL DETAIL",
        "PERSONAL INFORMATION",
        "PERSONAL INFORMATIONS",
        "PERSONAL DATA",
        "PERSONAL PARTICULARS",
        "PERSONAL PARTICULAR",
        "PERSONAL DOSSIER",
        "CONTACT INFORMATION",
        "CONTACT INFO",
        "CONTACT DETAILS",
        "CONTACT DETAIL",
        "CONTACTS",
        "CONTACT",
        "CONTACT INFORMATION AND PASSPORT INFORMATION",
        "PERSONAL INFORMATION AND CONTACT DETAILS",
        "PERSONAL INFO",
        "PERSONNEL DETAILS",
        "PERSONAL VITAE",
        "PERSONALDETAILS",
        "THÔNG TIN CÁ NHÂN",
        "THÔNG TIN LIÊN HỆ",
        "THÔNG TIN CÁ NHÂN VÀ LIÊN HỆ",
        "THÔNG TIN LIÊN LẠC",
        "LIÊN HỆ",
        "HỒ SƠ CÁ NHÂN",
    ],

    "hoc_van": [
        "EDUCATION",
        "EDUCATIONAL QUALIFICATION",
        "EDUCATIONAL QUALIFICATIONS",
        "EDUCATION QUALIFICATION",
        "EDUCATION QUALIFICATIONS",
        "ACADEMIC QUALIFICATION",
        "ACADEMIC QUALIFICATIONS",
        "EDUCATIONAL BACKGROUND",
        "ACADEMIC BACKGROUND",
        "EDUCATION BACKGROUND",
        "EDUCATIONAL HISTORY",
        "ACADEMIC HISTORY",
        "ACADEMIC RECORD",
        "ACADEMIC RECORDS",
        "ACADEMIC CREDENTIALS",
        "EDUCATIONAL CREDENTIALS",
        "EDUCATIONAL DETAILS",
        "EDUCATION DETAILS",
        "ACADEMIC DETAILS",
        "ACADEMICS",
        "BASIC ACADEMIC CREDENTIALS",
        "SECONDARY EDUCATION",
        "PROFESSIONAL EDUCATION",
        "FORMAL EDUCATION",
        "GENERAL EDUCATION",
        "ACADEMIC AND PROFESSIONAL QUALIFICATION",
        "EDUCATIONALQUALIFICATION",
        "ACADEMICDETAILS",
        "EDUCATIONAL PROFILE",
        "EDUCATION PROFILE",
        "HỌC VẤN",
        "TRÌNH ĐỘ HỌC VẤN",
        "TRÌNH O HỌC VẤN",
        "QUÁ TRÌNH HỌC TẬP",
        "QUÁ TRÌNH HỌC",
        "HỌC TẬP",
        "HỌC VẤN VÀ BẰNG CẤP",
        "HỌC VẤN / BẰNG CẤP",
        "HỌC VẤN CHUYÊN MÔN",
        "TRÌNH ĐỘ CHUYÊN MÔN",
    ],

    "ngon_ngu_lap_trinh": [
        "PROGRAMMING LANGUAGES",
        "PROGRAMMING LANGUAGE",
        "USED PROGRAMMING LANGUAGES",
        "MARKUP LANGUAGES",
        "CODING LANGUAGES",
        "CODING LANGUAGE",
        "COMPUTER PROGRAMMING LANGUAGES",
        "LANGUAGE OF PROGRAMMING",
        "NGÔN NGỮ LẬP TRÌNH",
        "CÁC NGÔN NGỮ LẬP TRÌNH",
        "NGÔN NGỮ LẬP TRÌNH SỬ DỤNG",
        "CÁC NGÔN NGỮ LẬP TRÌNH SỬ DỤNG",
        "NGÔN NGỮ CODE",
    ],

    "ky_nang": [
        "SKILLS",
        "SKILL",
        "KEY SKILLS",
        "TECHNICAL SKILLS",
        "PROFESSIONAL SKILLS",
        "CORE SKILLS",
        "SKILL HIGHLIGHTS",
        "SKILL SUMMARY",
        "SKILLS SUMMARY",
        "SKILLS SUMMARY OF PROFESSIONAL",
        "SKILLS AND ABILITIES",
        "SKILLS AND COMPETENCIES",
        "KEY SKILLS AND COMPETENCIES",
        "SKILL SET",
        "SKILL SETS",
        "CORE COMPETENCIES",
        "KEY COMPETENCIES",
        "TECHNICAL COMPETENCIES",
        "FUNCTIONAL COMPETENCIES",
        "PROFESSIONAL COMPETENCIES",
        "COMPETENCIES",
        "COMPETENCY",
        "IT SKILLS",
        "I T SKILLS",
        "COMPUTER SKILLS",
        "COMPUTER SKILL",
        "COMPUTER KNOWLEDGE",
        "COMPUTER KNOWLEDGE AND SKILLS",
        "COMPUTER KNOWLEDGE SKILLS",
        "SOFTWARE SKILLS",
        "SOFTWARE SKILL",
        "SOFTWARE KNOWLEDGE",
        "TECHNICAL KNOWLEDGE",
        "KNOWLEDGE AND SKILLS",
        "TOOLS",
        "TOOLS USED",
        "SOFTWARE TOOLS",
        "OFFICE TOOLS",
        "IT KNOWLEDGE",
        "TECHNICAL EXPERTISE",
        "AREAS OF EXPERTISE",
        "PROFICIENT SKILLS",
        "SPECIAL SKILLS",
        "KEY RESULT AREAS SKILLS",
        "KEY SKILL",
        "SKILLS USED",
        "TOOL",
        "TOOLS WORKED",
        "DESIGN TOOLS",
        "DESIGNING TOOLS",
        "WORK KNOWLEDGE",
        "ACADEMIC SKILLS",
        "SPECIALIZED SKILLS",
        "WORKING SKILLS",
        "RELEVANT SKILLS",
        "INTERNET KNOWLEDGE",
        "PROFESSIONAL KNOWLEDGE",
        "KỸ NĂNG",
        "CÁC KỸ NĂNG",
        "KỸ NĂNG CHUYÊN MÔN",
        "CÁC KỸ NĂNG CHUYÊN MÔN",
        "KỸ NĂNG CỨNG",
        "KỸ NĂNG TIN HỌC",
        "TIN HỌC",
        "KIẾN THỨC",
        "KIẾN THỨC CHUYÊN MÔN",
        "NĂNG LỰC",
        "NĂNG LỰC CHUYÊN MÔN",
        "NĂNG LỰC CÔNG NGHỆ",
        "CÔNG CỤ",
        "CÔNG NGHỆ",
    ],

    "ky_nang_khac": [
        "SOFT SKILLS",
        "SOFT SKILL",
        "OTHER SKILLS",
        "OTHER SKILL",
        "ADDITIONAL SKILLS",
        "PERSONAL SKILLS",
        "PERSONAL SKILL",
        "INTERPERSONAL SKILLS",
        "INTERPERSONAL SKILL",
        "COMMUNICATION SKILLS",
        "COMMUNICATION SKILL",
        "GOOD COMMUNICATION SKILLS",
        "PRESENTATION SKILLS",
        "GOOD LEADERSHIP SKILLS",
        "GOOD ANALYTICAL SKILLS",
        "EXCELLENT PROBLEM SOLVING SKILLS",
        "STRONG ANALYTICAL SKILLS",
        "PERSONAL COMPETENCY",
        "PERSONAL STRENGTHS",
        "PERSONAL STRENGTH",
        "PERSONAL QUALITIES",
        "PERSONAL ATTRIBUTES",
        "PERSONALITY TRAITS",
        "PERSONAL COMPETENCIES",
        "OTHER COMPETENCIES",
        "STRENGTHS",
        "STRENGTH",
        "KỸ NĂNG MỀM",
        "KỸ NĂNG KHÁC",
        "CÁC KỸ NĂNG KHÁC",
        "KỸ NĂNG CÁ NHÂN",
        "KỸ NĂNG GIAO TIẾP",
        "KỸ NĂNG QUẢN LÝ",
        "ĐIỂM MẠNH",
        "PHẨM CHẤT",
        "TỐ CHẤT",
    ],

    "chung_chi": [
        "PROFESSIONAL TRAINING",
        "CERTIFICATIONS",
        "CERTIFICATION",
        "CERTIFICATES",
        "CERTIFICATE",
        "PROFESSIONAL CERTIFICATIONS",
        "PROFESSIONAL CERTIFICATION",
        "OTHER CERTIFICATES",
        "OTHER CERTIFICATIONS",
        "TRAINING CERTIFICATION",
        "PROFESSIONAL CERTIFICATE PROGRAM",
        "PROFESSIONAL CERTIFICATE PROGRAMME",
        "TECHNICAL CERTIFICATIONS",
        "TECHNICAL CERTIFICATION",
        "CERTIFICATES AND TRAINING",
        "TRAINING AND CERTIFICATIONS",
        "TRAINING AND CERTIFICATES",
        "CERTIFICATION COURSES",
        "CERTIFICATE COURSES",
        "MISC CERTIFICATE COURSES",
        "COURSES AND CERTIFICATIONS",
        "LICENSES AND CERTIFICATIONS",
        "LICENSE AND CERTIFICATION",
        "TRANING AND CERTIFICATION",
        "CHỨNG CHỈ",
        "CÁC CHỨNG CHỈ",
        "CHỨNG NHẬN",
        "BẰNG CẤP VÀ CHỨNG CHỈ",
        "BẰNG CẤP / CHỨNG CHỈ",
        "CHỨNG CHỈ CHUYÊN MÔN",
        "CHỨNG CHỈ VÀ ĐÀO TẠO",
    ],

    "kinh_nghiem": [
        "WORK EXPERIENCE",
        "PROFESSIONAL EXPERIENCE",
        "PROFESSIONAL WORK EXPERIENCE",
        "WORKING EXPERIENCE",
        "WORK HISTORY",
        "WORK EXPERIENCES",
        "EMPLOYMENT HISTORY",
        "EMPLOYMENT RECORD",
        "EMPLOYMENT DETAILS",
        "EMPLOYMENT",
        "EMPLOYMENTS",
        "PRESENT EMPLOYMENT",
        "WORKEXPERIENCE",
        "PROFESSIONALEXPERIENCE",
        "DETAILS OF WORK EXPERIENCE",
        "WORKING EXPERIENCES",
        "PREVIOUS EMPLOYMENTS",
        "JOB EXPERIENCE",
        "CAREER HISTORY",
        "PREVIOUS EMPLOYMENT",
        "PREVIOUS EXPERIENCE",
        "RELEVANT EXPERIENCE",
        "PROFESSIONAL EXPERIENCES",
        "EXPERIENCES",
        "WORK EXPERIENCE INDIA",
        "WORK EXPERIENCE DETAILS",
        "KINH NGHIỆM LÀM VIỆC",
        "KINH NGHIỆM",
        "KINH NGHIỆM CÔNG VIỆC",
        "KINH NGHIỆM CÔNG TÁC",
        "KINH NGHIỆM CHUYÊN MÔN",
        "KINH NGHIỆM KHÁC",
        "QUÁ TRÌNH LÀM VIỆC",
        "QUÁ TRÌNH CÔNG TÁC",
        "LỊCH SỬ LÀM VIỆC",
    ],

    "du_an": [
        "PROJECTS",
        "PROJECT",
        "PROJECT DETAILS",
        "PROJECT DETAIL",
        "PROJECT DESCRIPTION",
        "PROJECTS HANDLED",
        "PROJECT HANDLED",
        "PROJECTS UNDERTAKEN",
        "PROJECT UNDERTAKEN",
        "PROJECTS INVOLVED",
        "PROJECT WORK",
        "PROJECT EXPERIENCE",
        "PROJECT SUMMARY",
        "PROJECTS SUMMARY",
        "ACADEMIC PROJECTS",
        "PERSONAL PROJECTS",
        "PERSONAL PROJECT",
        "MINI PROJECTS",
        "MINI PROJECT",
        "MAJOR PROJECTS",
        "MAJOR PROJECT",
        "MAIN PROJECT",
        "MINOR PROJECT",
        "B TECH PROJECT",
        "KEY PROJECTS",
        "RESEARCH PROJECTS",
        "SUMMER TRAINING AND PROJECT",
        "FINAL YEAR PROJECT",
        "FINAL YEAR PROJECTS",
        "PROJECTS DONE",
        "PROJECTS CARRIED OUT",
        "PROJECTS PARTICIPATED",
        "PROJECT TITLE",
        "NAME OF PROJECT",
        "BRIEF DESCRIPTION OF PROJECT",
        "DỰ ÁN",
        "CÁC DỰ ÁN",
        "DỰ ÁN CÁ NHÂN",
        "DỰ ÁN THAM GIA",
        "DỰ ÁN ĐÃ LÀM",
        "DỰ ÁN ĐÃ THỰC HIỆN",
        "MỘT SỐ DỰ ÁN ĐÃ THAM GIA VÀ HOÀN THÀNH",
        "ĐỒ ÁN",
        "ĐỒ ÁN TỐT NGHIỆP",
        "ĐỒ ÁN CÁ NHÂN",
        "SẢN PHẨM / DỰ ÁN",
        "SẢN PHẨM ĐÃ THỰC HIỆN",
    ],
}



CONTEXTUAL_SECTION_ALIASES = {
    "ngon_ngu_lap_trinh": [
        "PROGRAMMING",
        "PROGRAMMING SKILLS",
        "PROGRAMMING LANGUAGE SKILLS",
        "LANGUAGE USED",
        "LANGUAGES USED",
        "LANGUAGE SWIFT",
        "COMPUTER LANGUAGES",
        "COMPUTER LANGUAGES C",
        "LANGUAGE C",
        "LANGUAGES C C++",
        "NGÔN NGỮ",
        "CÁC NGÔN NGỮ",
        "NGÔN NGỮ SỬ DỤNG",
        "NGÔN NGỮ KHÁC",
    ],

    "hoc_van": [
        "QUALIFICATION",
        "QUALIFICATIONS",
        "PROFESSIONAL QUALIFICATION",
        "TECHNICAL QUALIFICATION",
        "ACADEMIC",
        "ACADEMIC PROFILE",
        "CORE QUALIFICATION",
        "CORE QUALIFICATIONS",
        "KEY QUALIFICATIONS",
        "BASIC QUALIFICATION",
        "EXTRA QUALIFICATION",
        "OTHER QUALIFICATIONS",
        "EDUCATIONAL",
        "ACADMIC QUALIFICATION",
        "ACADAMIC QUALIFICATION",
    ],

    "kinh_nghiem": [
        "EXPERIENCE",
        "EXPERIENCE DETAILS",
        "CAREER",
        "CAREER EXPERIENCE",
        "TOTAL EXPERIENCE",
        "ORGANIZATIONAL EXPERIENCE",
        "ORGANISATIONAL EXPERIENCE",
        "INDUSTRIAL EXPERIENCE",
        "INDUSTRY EXPERIENCE",
        "TEACHING EXPERIENCE",
        "TECHNICAL EXPERIENCE",
        "PAST EXPERIENCE",
        "CURRENT EXPERIENCE",
        "FIELD EXPERIENCE",
        "TRAINING EXPERIENCE",
    ],

    "ky_nang": [
        "KNOWLEDGE",
        "TECHNICAL",
        "PROFICIENCY",
    ],

    "chung_chi": [
        "TRAINING",
        "TRAININGS",
        "COURSES",
        "LICENSE",
        "LICENSES",
        "DRIVING LICENSE",
        "ADDITIONAL QUALIFICATION",
        "ADDITIONAL QUALIFICATIONS",
        "PROFESSIONAL DEVELOPMENT",
        "DEGREE CERTIFICATE",
    ],
}



BOUNDARY_ONLY_ALIASES = {
    "muc_tieu_nghe_nghiep": [
        "OBJECTIVE",
        "OBJECTIVES",
        "CAREER OBJECTIVE",
        "CAREER OBJECTIVES",
        "PROFESSIONAL OBJECTIVE",
        "PROFESSIONAL OBJECTIVES",
        "JOB OBJECTIVE",
        "JOB OBJECTIVES",
        "CAREER GOAL",
        "CAREER GOALS",
        "MY CAREER OBJECTIVE",
        "PERSONAL OBJECTIVE",
        "PERSONAL OBJECTIVES",
        "JOB SUMMARY",
        "WORK SUMMARY",
        "CARRIER SUMMARY",
        "SUMMARY OF SKILLS AND EXPERIENCE",
        "SUMMARY OF PROFESSIONAL EXPERIENCE",
        "ACADEMIC AND PROFESSIONAL PROFILE",
        "BRIEF PROFILE",
        "PROFILE SNAPSHOT",
        "CARRIER OBJECTIVE",
        "CARRIER OBJECTIVES",
        "CARRER OBJECTIVE",
        "CARRER OBJECTIVES",
        "CAREEROBJECTIVE",
        "MỤC TIÊU",
        "MỤC TIÊU NGHỀ NGHIỆP",
    ],

    "tom_tat_gioi_thieu": [
        "SUMMARY",
        "PROFESSIONAL SUMMARY",
        "EXECUTIVE SUMMARY",
        "CAREER SUMMARY",
        "PERSONAL SUMMARY",
        "EXPERIENCE SUMMARY",
        "SUMMARY OF EXPERIENCE",
        "SUMMARY OF WORK EXPERIENCE",
        "WORK EXPERIENCE SUMMARY",
        "SUMMARY OF QUALIFICATIONS",
        "SUMMARY OF QUALIFICATION",
        "PROFILE",
        "PROFILE SUMMARY",
        "PERSONAL PROFILE",
        "PERSONAL PROFILES",
        "PROFESSIONAL PROFILE",
        "EXECUTIVE PROFILE",
        "CAREER PROFILE",
        "JOB PROFILE",
        "RESUME SUMMARY",
        "PERSONAL STATEMENT",
        "GIỚI THIỆU",
        "GIỚI THIỆU BẢN THÂN",
        "GIỚI THIỆU VÀ MỤC TIÊU NGHỀ NGHIỆP",
        "TÓM TẮT",
        "TÓM LƯỢC",
    ],

    "ngoai_ngu_giao_tiep": [
        "LANGUAGES",
        "LANGUAGE",
        "LANGUAGES KNOWN",
        "LANGUAGE KNOWN",
        "KNOWN LANGUAGES",
        "LANGUAGE PROFICIENCY",
        "LANGUAGE SKILLS",
        "LANGUAGE SKILL",
        "LANGUAGE KNOW",
        "LANGUAGEKNOWN",
        "LANGUAGES COMMUNICATION SKILLS",
        "LINGUISTIC SKILLS",
        "LANGUAGES SPOKEN",
        "FOREIGN LANGUAGE",
        "FOREIGN LANGUAGES",
        "MOTHER TONGUE",
        "NGOẠI NGỮ",
        "TRÌNH ĐỘ NGOẠI NGỮ",
        "NGOẠI NGỮ TIẾNG ANH",
        "TIẾNG ANH",
    ],

    "thanh_tich_giai_thuong": [
        "ACHIEVEMENTS",
        "ACHIEVEMENT",
        "AWARDS",
        "AWARD",
        "HONORS",
        "HONOURS",
        "HONORS AND AWARDS",
        "HONORS AWARDS",
        "AWARDS AND ACHIEVEMENTS",
        "ACHIEVEMENTS AND AWARDS",
        "KEY ACHIEVEMENTS",
        "ACADEMIC ACHIEVEMENTS",
        "PROFESSIONAL ACHIEVEMENTS",
        "CAREER ACHIEVEMENTS",
        "MAJOR ACHIEVEMENTS",
        "THÀNH TÍCH",
        "THÀNH TÍCH NỔI BẬT",
        "GIẢI THƯỞNG",
        "DANH HIỆU VÀ GIẢI THƯỞNG",
    ],

    "hoat_dong": [
        "ACTIVITIES",
        "ACTIVITY",
        "OTHER ACTIVITIES",
        "EXTRA ACTIVITIES",
        "EXTRA CURRICULAR ACTIVITIES",
        "EXTRACURRICULAR ACTIVITIES",
        "EXTRACURRICULAR",
        "EXTRA CURRICULAR ACTIVITY",
        "EXTRA CURRICULARS ACTIVITIES",
        "EXTRA AND CO CURRICULAR ACTIVITIES",
        "CO CURRICULAR ACTIVITES",
        "COCURRICULAR ACTIVITIES",
        "ACTIVITES",
        "ACTIVITES PARTICIPATED",
        "SOCIAL ACTIVITIES",
        "CO SCHOLASTIC ACTIVITIES",
        "CO CURRICULAR ACTIVITIES",
        "CURRICULAR ACTIVITIES",
        "VOLUNTEER",
        "VOLUNTEER EXPERIENCE",
        "VOLUNTEER WORK",
        "COMMUNITY SERVICE",
        "HOẠT ĐỘNG",
        "HOẠT ĐỘNG NGOẠI KHÓA",
        "HOẠT ĐỘNG TÌNH NGUYỆN",
    ],

    "so_thich": [
        "HOBBIES",
        "HOBBY",
        "INTERESTS",
        "INTEREST",
        "AREA OF INTEREST",
        "AREAS OF INTEREST",
        "FIELD OF INTEREST",
        "INTEREST AND HOBBIES",
        "INTERESTS AND HOBBIES",
        "HOBBIES AND INTERESTS",
        "HOBBIES AND INTEREST",
        "INTEREST AND HOBBIES",
        "INTEREST HOBBIES",
        "HOBIES AND INTERESTS",
        "HOBIES INTERESTS",
        "OTHER INTERESTS",
        "GENERAL INTERESTS",
        "MY HOBBIES",
        "PASTIME INTEREST",
        "PERSONAL INTERESTS",
        "SO THÍCH",
        "SỞ THÍCH",
        "SỞ THÍCH VÀ ĐAM MÊ",
    ],

    "nguoi_tham_khao": [
        "REFERENCES",
        "REFERENCE",
        "PROFESSIONAL REFERENCES",
        "REFERENCES ON REQUEST",
        "REFERENCES AVAILABLE ON REQUEST",
        "REFERENCES AVAILABLE UPON REQUEST",
        "REFEREES",
        "NGƯỜI THAM KHẢO",
        "THÔNG TIN NGƯỜI THAM KHẢO",
        "NGƯỜI LIÊN HỆ",
    ],

    "thong_tin_bo_sung": [
        "ADDITIONAL INFORMATION",
        "OTHER INFORMATION",
        "ADDITIONAL DETAILS",
        "OTHER DETAILS",
        "ADDITIONAL",
        "OTHER",
        "OTHERS",
        "DECLARATION",
        "PERSONAL DECLARATION",
        "PASSPORT DETAILS",
        "VISA DETAILS",
        "LICENSE DETAILS",
        "THÔNG TIN THÊM",
        "PUBLICATION",
        "PUBLICATIONS",
        "PUBLICATIONS RESEARCH",
        "RESEARCH",
        "RESEARCH EXPERIENCE",
        "PUBLICATIONS AND RESEARCH",
        "THÔNG TIN BỔ SUNG",
        "THÔNG TIN KHÁC",
    ],
}



COMBINED_SECTION_ALIASES = {
    "EDUCATION AND CERTIFICATION": ["hoc_van", "chung_chi"],
    "EDUCATION AND CERTIFICATIONS": ["hoc_van", "chung_chi"],
    "EDUCATION AND CERTIFICATES": ["hoc_van", "chung_chi"],
    "EDUCATION AND TRAINING": ["hoc_van", "chung_chi"],
    "HỌC VẤN VÀ CHỨNG CHỈ": ["hoc_van", "chung_chi"],
    "HỌC VẤN / CHỨNG CHỈ": ["hoc_van", "chung_chi"],
    "KINH NGHIỆM VÀ DỰ ÁN": ["kinh_nghiem", "du_an"],
    "KINH NGHIỆM / DỰ ÁN": ["kinh_nghiem", "du_an"],
    "EXPERIENCE AND PROJECTS": ["kinh_nghiem", "du_an"],
    "WORK EXPERIENCE AND PROJECTS": ["kinh_nghiem", "du_an"],
    "SKILLS AND PROGRAMMING LANGUAGES": ["ky_nang", "ngon_ngu_lap_trinh"],
    "KỸ NĂNG VÀ NGÔN NGỮ LẬP TRÌNH": ["ky_nang", "ngon_ngu_lap_trinh"],
}



_LEADING_NUMBER = re.compile(
    r"^\s*(?:\d{1,2}|[ivxlcdm]{1,6})\s*[.)\]:-]\s*",
    flags=re.IGNORECASE,
)
_NON_ALNUM = re.compile(r"[^A-Z0-9]+")
_MULTI_SPACE = re.compile(r"\s+")


def normalize_heading(text: str) -> str:
    """
    Chuẩn hóa một dòng heading:
    - Bỏ số thứ tự đầu dòng: '1. EDUCATION', 'II) SKILLS'.
    - Bỏ dấu tiếng Việt: 'HỌC VẤN' -> 'HOC VAN'.
    - Chuẩn hóa chữ hoa/thường.
    - Chuẩn hóa '&' thành 'AND'.
    - Bỏ bullet, emoji và dấu câu thừa.
    - Gom nhiều khoảng trắng thành một.
    """
    if not text:
        return ""

    text = str(text).strip()
    text = _LEADING_NUMBER.sub("", text)

    text = text.replace("đ", "d").replace("Đ", "D")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(
        char for char in text
        if not unicodedata.combining(char)
    )

    text = text.upper().replace("&", " AND ")
    text = _NON_ALNUM.sub(" ", text)
    text = _MULTI_SPACE.sub(" ", text).strip()
    return text


def _build_index() -> dict[str, tuple[str, str]]:
    index: dict[str, tuple[str, str]] = {}

    groups = (
        ("target", SECTION_ALIASES),
        ("contextual", CONTEXTUAL_SECTION_ALIASES),
        ("boundary_only", BOUNDARY_ONLY_ALIASES),
    )

    for kind, collection in groups:
        for canonical_name, aliases in collection.items():
            for alias in aliases:
                normalized = normalize_heading(alias)
                if not normalized:
                    continue

                if normalized in index:
                    previous = index[normalized]
                    if previous == (kind, canonical_name):
                        continue
                    raise ValueError(
                        f"Alias bị trùng sau normalize: {alias!r} "
                        f"-> {normalized!r}; đã thuộc {previous}"
                    )

                index[normalized] = (kind, canonical_name)

    for alias, sections in COMBINED_SECTION_ALIASES.items():
        normalized = normalize_heading(alias)
        if normalized in index:
            raise ValueError(
                f"Combined alias bị trùng với alias khác: {alias!r}"
            )
        index[normalized] = ("combined", ",".join(sections))

    return index


_ALIAS_INDEX = _build_index()


def _build_prefix_index() -> dict[str, list[tuple[str, re.Pattern, tuple[str, str]]]]:
    prefix_index: dict[str, list[tuple[str, re.Pattern, tuple[str, str]]]] = {}

    for alias, classification in _ALIAS_INDEX.items():
        words = alias.split()
        first_word = words[0]
        word_pattern = r"[^A-Z0-9]+".join(re.escape(word) for word in words)
        pattern = re.compile(
            r"^\s*(?:\d{1,2}\s*[.)\]:-]\s*)?"
            r"[^A-Z0-9]*"
            + word_pattern
            + r"\s*[:|–—-]\s*",
            flags=re.IGNORECASE,
        )
        prefix_index.setdefault(first_word, []).append(
            (alias, pattern, classification)
        )

    for first_word in prefix_index:
        prefix_index[first_word].sort(
            key=lambda item: len(item[0]),
            reverse=True,
        )

    return prefix_index


_PREFIX_ALIAS_INDEX = _build_prefix_index()


def match_section_heading(
    line: str,
    *,
    include_contextual: bool = False,
) -> Optional[dict]:
   
    normalized = normalize_heading(line)
    if not normalized:
        return None

    result = _ALIAS_INDEX.get(normalized)

    # "PERSONAL DETAILS: Name ...", "EDUCATION - University ...".
    matched_alias = normalized
    if (
        result is None
        and len(str(line)) <= 200
        and any(separator in str(line) for separator in (":", "|", "–", "—", "-"))
    ):
        raw = str(line).replace("đ", "d").replace("Đ", "D")
        raw = unicodedata.normalize("NFKD", raw)
        raw = "".join(
            char for char in raw
            if not unicodedata.combining(char)
        ).upper().replace("&", " AND ")

        first_word = normalized.split(" ", 1)[0]
        for alias, pattern, classification in _PREFIX_ALIAS_INDEX.get(first_word, []):
            if pattern.match(raw):
                result = classification
                matched_alias = alias
                break

    if result is None:
        return None

    kind, canonical_name = result

    if kind == "contextual" and not include_contextual:
        return None

    if kind == "combined":
        return {
            "kind": "combined",
            "sections": canonical_name.split(","),
            "normalized": matched_alias,
        }

    return {
        "kind": kind,
        "section": canonical_name,
        "normalized": matched_alias,
    }


def get_all_aliases(
    *,
    include_contextual: bool = True,
    include_boundary_only: bool = True,
    include_combined: bool = True,
) -> dict:
    result = {
        "target_sections": {
            key: list(values)
            for key, values in SECTION_ALIASES.items()
        }
    }

    if include_contextual:
        result["contextual_sections"] = {
            key: list(values)
            for key, values in CONTEXTUAL_SECTION_ALIASES.items()
        }

    if include_boundary_only:
        result["boundary_only_sections"] = {
            key: list(values)
            for key, values in BOUNDARY_ONLY_ALIASES.items()
        }

    if include_combined:
        result["combined_sections"] = {
            key: list(values)
            for key, values in COMBINED_SECTION_ALIASES.items()
        }

    return result
