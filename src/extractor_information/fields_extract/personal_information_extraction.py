import re


EMAIL_PATTERN = re.compile(
    r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b',
    re.IGNORECASE
)

PHONE_PATTERN = re.compile(
    r'(?<!\w)(?:\+?\d{1,3}[\s.-]?)?'
    r'(?:\(?\d{2,4}\)?[\s.-]?)?'
    r'\d{3,4}[\s.-]?\d{3,4}(?!\w)'
)

NAME_LABEL_PATTERN = re.compile(
    r'^\s*(?:'
    r'full\s+name|'
    r'candidate\s+name|'
    r'name|'
    r'họ\s+và\s+tên|'
    r'họ\s+tên'
    r')\s*[:：\-]\s*(.+?)\s*$',
    re.IGNORECASE
)

def extract_phone(text: str) -> str:
    if not text:
        return ""

    matches = PHONE_PATTERN.findall(text)

    for phone in matches:
        digits = re.sub(r'\D', '', phone)

        if 9 <= len(digits) <= 15:
            return phone.strip()

    return ""

def extract_email(text: str) -> str:
    if not text:
        return ""

    match = EMAIL_PATTERN.search(text)

    return match.group(0) if match else ""

def is_possible_name(line: str) -> bool:
    line = line.strip()

    if not line or len(line) > 70:
        return False

    if re.search(r'\d|@', line):
        return False

    words = line.split()

    if not 2 <= len(words) <= 5:
        return False

    if re.search(r'[.!?;]', line):
        return False

    return True

def normalize_name_candidate(line: str) -> str:
    line = line.strip()
    line = re.sub(r'^[\s\-•*|:]+|[\s\-•*|:]+$', '', line)
    line = re.sub(r'\s+', ' ', line)
    return line

def extract_name(text: str) -> str:
    if not text:
        return ""

    lines = [
        normalize_name_candidate(line)
        for line in text.splitlines()
        if line.strip()
    ]

    for line in lines:
        match = NAME_LABEL_PATTERN.match(line)

        if match:
            candidate = normalize_name_candidate(match.group(1))

            if is_possible_name(candidate):
                return candidate

    # Priority 2: Tìm tên trong phần đầu CV
    for line in lines[:10]:
        if is_possible_name(line):
            return line

    return ""

def extract_personal_info(text: str) -> dict:
    return {
        "ho_ten": extract_name(text),
        "email": extract_email(text),
        "so_dien_thoai": extract_phone(text)
    }
