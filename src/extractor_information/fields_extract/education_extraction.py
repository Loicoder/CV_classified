import re
import unicodedata


DEGREE_KEYWORDS = {
    "phd",
    "ph.d",
    "doctor",
    "doctorate",
    "doctoral",

    "master",
    "masters",
    "m.sc",
    "msc",
    "m.s",
    "mba",
    "ma",
    "m.a",

    "bachelor",
    "bachelors",
    "b.tech",
    "btech",
    "b.e",
    "be",
    "b.sc",
    "bsc",
    "b.s",
    "ba",
    "b.a",
    "bba",
    "associate",
    "diploma",
    "degree",
    "cử nhân",
    "thạc sĩ",
    "tiến sĩ",
    "cao đẳng",
    "đại học",
}

INSTITUTION_KEYWORDS = {
    "university",
    "universities",
    "college",
    "institute",
    "school",
    "academy",
    "polytechnic",
    "faculty",
    "trường đại học",
    "cao đẳng",
    "học viện",
}

MAJOR_INDICATORS = {
    "in",
    "major:",
    "major in",
    "specialization:",
    "specialisation:",
    "specialized in",
    "specialised in",
    "chuyên ngành:",
    "ngành:",
}

EDUCATION_METADATA = {
    "degree",
    "period",
    "institution",
    "remarks",
    "education",
    "academic background",
    "educational background",
    "qualification",
    "qualifications",
    "school",
    "university",
    "year",
    "graduation",
}

YEAR_PATTERN = re.compile(
    r'(?<!\d)(?:19|20)\d{2}(?!\d)'
)

DATE_RANGE_PATTERN = re.compile(
    r'(?<!\d)((?:19|20)\d{2})\s*'
    r'(?:-|–|—|to|until|till|đến)\s*'
    r'((?:19|20)\d{2}|present|current|now|nay)',
    re.IGNORECASE
)

def normalize_text(text: str) -> str:


    if not text:
        return ""

    text = unicodedata.normalize("NFC", text)

    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")

    text = re.sub(r'\s+', ' ', text)

    return text.strip()


def normalize_keyword(text: str) -> str:
 
    text = unicodedata.normalize("NFD", text)

    text = "".join(
        char for char in text
        if unicodedata.category(char) != "Mn"
    )

    return text.lower().strip()

def extract_degree(text: str) -> str:

    if not text:
        return ""

    patterns = [
        r'\b(?:'
        r'bachelor|master|doctor|doctorate|'
        r'associate|diploma'
        r')\s+(?:of|in)\s+[A-Za-z][A-Za-z\s&/-]*',

        r'\b(?:'
        r'Ph\.?\s?D\.?|'
        r'M\.?\s?Sc\.?|'
        r'M\.?\s?A\.?|'
        r'M\.?\s?B\.?\s?A\.?|'
        r'B\.?\s?Tech\.?|'
        r'B\.?\s?E\.?|'
        r'B\.?\s?Sc\.?|'
        r'B\.?\s?A\.?|'
        r'B\.?\s?B\.?\s?A\.?'
        r')\b',

        r'\b(?:'
        r'Cử nhân|Thạc sĩ|Tiến sĩ|'
        r'Cao đẳng|Đại học'
        r')\b',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            return normalize_text(match.group(0))

    return ""

def extract_major(text: str, degree: str = "") -> str:
 
    if not text:
        return ""

    patterns = [
        r'(?:major\s+in|major|specialization|specialisation)'
        r'\s*[:\-]?\s*(.+?)(?:\n|$)',

        r'(?:chuyên ngành|ngành)'
        r'\s*[:\-]?\s*(.+?)(?:\n|$)',
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            return normalize_text(match.group(1))

    if degree:
        escaped_degree = re.escape(degree)

        pattern = (
            escaped_degree +
            r'\s+in\s+(.+?)(?:\n|$)'
        )

        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            return normalize_text(match.group(1))

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for index, line in enumerate(lines):
        if re.search(
            r'\b(?:bachelor|master|doctor|degree)\b',
            line,
            re.IGNORECASE
        ):
            if re.search(r'\bin\s*$', line, re.IGNORECASE):
                if index + 1 < len(lines):
                    return lines[index + 1]

    return ""


def extract_graduation_year(text: str):
  
    if not text:
        return None

    ranges = list(DATE_RANGE_PATTERN.finditer(text))

    if ranges:
        end_year = ranges[-1].group(2)

        if end_year.isdigit():
            return int(end_year)

        return None

    years = YEAR_PATTERN.findall(text)

    if years:
        return int(max(years))

    return None

def is_institution_candidate(line: str) -> bool:
  
    normalized = normalize_keyword(line)

    if not normalized:
        return False

    if len(line) > 150:
        return False

    if re.search(r'\d{4}', line):
        return False

    if any(
        keyword in normalized
        for keyword in INSTITUTION_KEYWORDS
    ):
        return True

    return False


def extract_institution(text: str) -> str:

    if not text:
        return ""

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    for index, line in enumerate(lines):
        if is_institution_candidate(line):
            return normalize_text(line)

    return ""


def is_degree_line(line: str) -> bool:


    normalized = normalize_keyword(line)

    if not normalized:
        return False

    return any(
        re.search(
            rf'(?<!\w){re.escape(normalize_keyword(keyword))}(?!\w)',
            normalized
        )
        for keyword in DEGREE_KEYWORDS
    )


def split_education_records(text: str) -> list[str]:


    if not text:
        return []

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    records = []
    current_record = []

    for line in lines:
        if normalize_keyword(line).strip(":") in EDUCATION_METADATA:
            continue

        if is_degree_line(line):
            if current_record:
                records.append("\n".join(current_record))

            current_record = [line]

        elif current_record:
            current_record.append(line)

    if current_record:
        records.append("\n".join(current_record))

    if not records and lines:
        records.append("\n".join(lines))

    return records

def extract_education_record(record_text: str) -> dict:

    degree = extract_degree(record_text)

    return {
        "truong": extract_institution(record_text),
        "chuyen_nganh": extract_major(record_text, degree),
        "bang_cap": degree,
        "nam_tot_nghiep": extract_graduation_year(record_text)
    }


def extract_education(section_text: str) -> list[dict]:


    if not section_text:
        return []

    records = split_education_records(section_text)

    results = []

    for record in records:
        education = extract_education_record(record)

        if any(education.values()):
            results.append(education)

    return results