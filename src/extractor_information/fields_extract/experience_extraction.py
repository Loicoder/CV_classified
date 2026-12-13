"""Rule-based extraction of work experience records."""

from __future__ import annotations

import re

from .common import clean_value, normalize_for_match, nonempty_lines, split_paragraphs

MONTH = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE_POINT = rf"(?:{MONTH}\.?\s+\d{{4}}|\d{{1,2}}[/-]\d{{4}}|(?:19|20)\d{{2}}|present|current|now|nay|hiện tại)"
DATE_RANGE_RE = re.compile(
    rf"(?P<start>{DATE_POINT})\s*(?:-|–|—|to|until|till|đến)\s*(?P<end>{DATE_POINT})",
    re.IGNORECASE,
)
TITLE_WORDS = (
    "developer", "engineer", "programmer", "analyst", "designer", "tester", "quality assurance",
    "manager", "intern", "consultant", "specialist", "assistant", "officer", "executive",
    "coordinator", "leader", "architect", "accountant", "marketing", "sales", "nhan vien",
    "thuc tap", "truong nhom", "quan ly", "ky su", "lap trinh vien",
)
COMPANY_WORDS = (
    "company", "corporation", "corp", "inc", "ltd", "llc", "jsc", "joint stock",
    "limited", "group", "technologies", "technology", "solutions", "bank", "agency",
    "cong ty", "tnhh", "co phan", "tap doan",
)


def _has_date_range(text: str) -> bool:
    return bool(DATE_RANGE_RE.search(text or ""))


def split_experience_records(section_text: str) -> list[str]:
    """Split experience text into likely job records.

    Blank paragraphs are preferred. If a paragraph contains several dated jobs,
    date-range lines are used as approximate boundaries.
    """
    if not section_text:
        return []

    records: list[str] = []
    for paragraph in split_paragraphs(section_text):
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if not lines:
            continue
        current: list[str] = []
        current_has_date = False
        for line in lines:
            line_has_date = _has_date_range(line)
            if line_has_date and current_has_date:
                records.append("\n".join(current))
                current = [line]
                current_has_date = True
            else:
                current.append(line)
                current_has_date = current_has_date or line_has_date
        if current:
            records.append("\n".join(current))
    return records


def _extract_dates(text: str) -> tuple[str, str]:
    match = DATE_RANGE_RE.search(text or "")
    if not match:
        return "", ""
    return clean_value(match.group("start")), clean_value(match.group("end"))


def _remove_dates(text: str) -> str:
    return clean_value(DATE_RANGE_RE.sub("", text or ""))


def _label_value(lines: list[str], labels: tuple[str, ...]) -> str:
    label_pattern = "|".join(sorted((re.escape(label) for label in labels), key=len, reverse=True))
    pattern = re.compile(rf"(?i)^\s*(?:{label_pattern})\s*[:：-]\s*(.+)$")
    for line in lines:
        match = pattern.match(line)
        if match:
            return clean_value(match.group(1))
    return ""


def extract_experience_record(record_text: str) -> dict:
    lines = nonempty_lines(record_text)
    if not lines:
        return {
            "cong_ty": "", "chuc_danh": "", "thoi_gian_bat_dau": "",
            "thoi_gian_ket_thuc": "", "mo_ta_cong_viec": "",
        }

    company = _label_value(lines, ("company", "organization", "organisation", "employer", "cong ty", "don vi"))
    title = _label_value(lines, ("job title", "position", "title", "role", "chuc danh", "vi tri"))

    start, end = _extract_dates("\n".join(lines))

    # Split compact header rows: Job title | Company | Jan 2022 - Present.
    header_parts: list[str] = []
    for line in lines[:3]:
        without_date = _remove_dates(line)
        if "|" in without_date:
            header_parts.extend(clean_value(part) for part in without_date.split("|") if clean_value(part))
        elif without_date:
            header_parts.append(without_date)

    candidates = []
    for line in lines:
        candidate = _remove_dates(line)
        candidate = re.sub(r"(?i)^\s*(?:company|organization|organisation|employer|job title|position|title|role|chuc danh|vi tri)\s*[:：-]\s*", "", candidate)
        candidate = clean_value(candidate)
        if not candidate or len(candidate) > 120:
            continue
        if candidate.startswith(("-", "•", "*")):
            continue
        if len(candidate.split()) > 12:
            continue
        candidates.append(candidate)

    if not title:
        for candidate in header_parts + candidates:
            normalized = normalize_for_match(candidate)
            if any(word in normalized for word in TITLE_WORDS):
                title = candidate
                break
    if not title and candidates:
        title = candidates[0]

    if not company:
        for candidate in header_parts + candidates:
            normalized = normalize_for_match(candidate)
            if any(word in normalized for word in COMPANY_WORDS) and normalize_for_match(candidate) != normalize_for_match(title):
                company = candidate
                break

    if not company:
        # In many CVs, title and company are the first two short header lines.
        for candidate in candidates:
            if normalize_for_match(candidate) != normalize_for_match(title):
                company = candidate
                break

    # Work descriptions: remove labels, the selected header fields and date-only lines.
    description_lines: list[str] = []
    for line in lines:
        if DATE_RANGE_RE.fullmatch(line.strip()):
            continue
        normalized = normalize_for_match(line)
        if re.match(r"(?i)^\s*(?:company|organization|organisation|employer|job title|position|title|role|chuc danh|vi tri)\s*[:：-]", line):
            continue
        cleaned = _remove_dates(line)
        if not cleaned:
            continue
        if normalize_for_match(cleaned) in {normalize_for_match(title), normalize_for_match(company)}:
            continue
        # Strip compact header data from descriptions when they share a line.
        if "|" in cleaned and any(normalize_for_match(x) in normalize_for_match(cleaned) for x in (title, company) if x):
            remainder = [part for part in cleaned.split("|")
                         if normalize_for_match(part) not in {normalize_for_match(title), normalize_for_match(company)}]
            cleaned = clean_value(" ".join(remainder))
        if cleaned:
            description_lines.append(cleaned)

    description = " ".join(description_lines)
    description = re.sub(r"\s+", " ", description).strip()

    return {
        "cong_ty": company,
        "chuc_danh": title,
        "thoi_gian_bat_dau": start,
        "thoi_gian_ket_thuc": end,
        "mo_ta_cong_viec": description,
    }


def extract_experience(section_text: str) -> list[dict]:
    results = []
    for record in split_experience_records(section_text):
        experience = extract_experience_record(record)
        if any(experience.values()):
            results.append(experience)
    return results
