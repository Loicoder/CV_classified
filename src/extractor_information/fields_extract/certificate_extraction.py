"""Rule-based extraction of certificate name, issuer and issue year."""

from __future__ import annotations

import re

from .common import clean_value, dedupe_preserve_order, normalize_for_match, nonempty_lines, split_paragraphs

YEAR_RE = re.compile(r"(?<!\d)((?:19|20)\d{2})(?!\d)")
CERTIFICATE_CUES = (
    "certificate", "certification", "certified", "chung chi", "ielts", "toeic",
    "toefl", "mos", "pmp", "psm", "ccna", "ccnp", "aws certified", "google certificate",
    "microsoft certified", "cfa", "acca", "hsk", "jlpt", "topik",
)
ISSUER_NAMES = (
    "Amazon Web Services", "AWS", "Google", "Microsoft", "Cisco", "Coursera",
    "edX", "Udemy", "LinkedIn Learning", "British Council", "IDP", "ETS",
    "Pearson", "Oracle", "IBM", "Meta", "Adobe", "PMI", "Scrum.org",
    "Cambridge Assessment", "VSTEP", "Đại học", "Trường",
)


def _is_certificate_start(line: str) -> bool:
    normalized = normalize_for_match(line)
    return any(cue in normalized for cue in CERTIFICATE_CUES)


def split_certificate_records(section_text: str) -> list[str]:
    """Split a certificate section into likely records.

    Blank lines and clear certificate-name lines are used as boundaries.
    A record may span multiple lines (name, issuer, date).
    """
    if not section_text:
        return []

    records: list[str] = []
    for paragraph in split_paragraphs(section_text):
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        if not lines:
            continue
        current: list[str] = []
        for line in lines:
            if current and _is_certificate_start(line) and any(_is_certificate_start(x) for x in current):
                records.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            records.append("\n".join(current))
    return records


def _parse_inline_fields(line: str) -> list[str]:
    # Pipe/semicolon are common separators between certificate, issuer and year.
    parts = re.split(r"\s*(?:\||;|•)\s*", line)
    return [clean_value(part) for part in parts if clean_value(part)]


def extract_certificate_record(record_text: str) -> dict:
    lines = nonempty_lines(record_text)
    if not lines:
        return {"ten_chung_chi": "", "to_chuc_cap": "", "nam_cap": None}

    name = ""
    issuer = ""
    year = None

    # Explicit labels have priority.
    name_pattern = re.compile(
        r"(?i)^\s*(?:certificate name|certificate|certification|chung chi|ten chung chi)\s*[:：-]\s*(.+)$"
    )
    issuer_pattern = re.compile(
        r"(?i)^\s*(?:issuer|issued by|organization|organisation|to chuc cap|don vi cap)\s*[:：-]\s*(.+)$"
    )
    for line in lines:
        match = name_pattern.match(line)
        if match and not name:
            name = clean_value(match.group(1))
        match = issuer_pattern.match(line)
        if match and not issuer:
            issuer = clean_value(match.group(1))
        year_match = YEAR_RE.search(line)
        if year_match:
            year = int(year_match.group(1))

    # Split compact forms such as: IELTS 7.5 | British Council | 2022.
    compact_parts: list[str] = []
    for line in lines:
        compact_parts.extend(_parse_inline_fields(line))

    # Prefer issuer matches in individual fields. This avoids mistaking
    # "AWS Certified ..." or "IELTS ..." for the issuer just because the
    # certificate title contains a provider/exam abbreviation.
    if not issuer:
        for part in compact_parts:
            normalized = normalize_for_match(part)
            known_issuer = next(
                (candidate for candidate in ISSUER_NAMES
                 if normalize_for_match(candidate) == normalized
                 or (len(normalize_for_match(candidate)) > 5
                     and normalize_for_match(candidate) in normalized)),
                None,
            )
            if known_issuer:
                issuer = part
                break

    # Fallback for an issuer on its own line or written as "Issued by ...".
    if not issuer:
        for line in lines:
            match = issuer_pattern.match(line)
            if match:
                issuer = clean_value(match.group(1))
                break
            normalized = normalize_for_match(line)
            for candidate in ISSUER_NAMES:
                candidate_normalized = normalize_for_match(candidate)
                if candidate_normalized == normalized:
                    issuer = clean_value(line)
                    break
            if issuer:
                break

    if not name:
        for part in compact_parts:
            if YEAR_RE.fullmatch(part):
                continue
            normalized = normalize_for_match(part)
            if not normalized:
                continue
            if issuer and normalized == normalize_for_match(issuer):
                continue
            if re.match(r"(?i)^(?:issuer|issued by|organization|organisation|year|nam cap)\b", normalized):
                continue
            if re.search(r"[A-Za-zÀ-ỹ]", part):
                name = clean_value(part)
                break

    # Last fallback: select the first meaningful line that is not a date or
    # an issuer-only line.
    if not name:
        for line in lines:
            normalized = normalize_for_match(line)
            if YEAR_RE.search(line):
                candidate = clean_value(YEAR_RE.sub("", line))
            else:
                candidate = clean_value(line)
            if not candidate or (issuer and normalize_for_match(candidate) == normalize_for_match(issuer)):
                continue
            if re.match(r"(?i)^(?:issuer|issued by|organization|organisation|year|nam cap)\b", normalized):
                continue
            name = candidate
            break

    return {
        "ten_chung_chi": name,
        "to_chuc_cap": issuer,
        "nam_cap": year,
    }


def extract_certificates(section_text: str) -> list[dict]:
    results = []
    seen = set()
    for record in split_certificate_records(section_text):
        certificate = extract_certificate_record(record)
        if not any(certificate.values()):
            continue
        key = normalize_for_match(certificate["ten_chung_chi"])
        key = key or normalize_for_match(record)
        if key not in seen:
            seen.add(key)
            results.append(certificate)
    return results
