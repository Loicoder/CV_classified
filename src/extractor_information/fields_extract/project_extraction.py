"""Rule-based extraction of project records from a CV section."""

from __future__ import annotations

import re

from .common import clean_value, dedupe_preserve_order, normalize_for_match, nonempty_lines, split_inline_items, split_paragraphs
from .skills_extraction import find_known_technical_terms

PROJECT_START_RE = re.compile(r"(?i)^\s*(?:project|du an)\s*(?:#?\d+\s*)?[:：-]")
PROJECT_LABELS = ("project name", "project", "ten du an", "du an")
ROLE_LABELS = ("role", "position", "responsibility", "vai tro", "chuc vu")
TECH_LABELS = ("technologies", "technology", "tech stack", "tools", "frameworks", "cong nghe", "cong nghe su dung", "ky thuat")
DESCRIPTION_LABELS = ("description", "summary", "mo ta", "tom tat")


def split_project_records(section_text: str) -> list[str]:
    """Split project sections by blank lines and explicit Project/Dự án headings."""
    if not section_text:
        return []

    records: list[str] = []
    for paragraph in split_paragraphs(section_text):
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        current: list[str] = []
        for line in lines:
            if current and PROJECT_START_RE.match(line):
                records.append("\n".join(current))
                current = [line]
            else:
                current.append(line)
        if current:
            records.append("\n".join(current))
    return records


def _label_value(lines: list[str], labels: tuple[str, ...]) -> str:
    label_pattern = "|".join(sorted((re.escape(label) for label in labels), key=len, reverse=True))
    pattern = re.compile(rf"(?i)^\s*(?:{label_pattern})\s*[:：-]\s*(.+)$")
    for line in lines:
        match = pattern.match(line)
        if match:
            return clean_value(match.group(1))
    return ""


def _extract_technologies(lines: list[str], full_record: str) -> list[str]:
    values: list[str] = []
    tech_label_pattern = re.compile(
        r"(?i)^\s*(?:technologies|technology|tech stack|tools|frameworks|cong nghe|cong nghe su dung|ky thuat)\s*[:：-]\s*(.+)$"
    )
    for line in lines:
        match = tech_label_pattern.match(line)
        if match:
            values.extend(split_inline_items(match.group(1)))
    # Known tools/languages are also detected in project descriptions.
    known = find_known_technical_terms(full_record)
    return dedupe_preserve_order(known + values)


def extract_project_record(record_text: str) -> dict:
    lines = nonempty_lines(record_text)
    if not lines:
        return {"ten_du_an": "", "vai_tro": "", "cong_nghe_su_dung": [], "mo_ta": ""}

    name = _label_value(lines, PROJECT_LABELS)
    role = _label_value(lines, ROLE_LABELS)
    description_label = _label_value(lines, DESCRIPTION_LABELS)
    technologies = _extract_technologies(lines, record_text)

    if not name:
        for line in lines:
            candidate = clean_value(line)
            if PROJECT_START_RE.match(candidate):
                candidate = clean_value(PROJECT_START_RE.sub("", candidate))
            normalized = normalize_for_match(candidate)
            if not candidate or len(candidate) > 100:
                continue
            if re.match(r"(?i)^(role|position|responsibility|technologies|tech stack|tools|description|summary|vai tro|cong nghe|mo ta)\s*[:：-]", candidate):
                continue
            if len(candidate.split()) <= 12:
                name = candidate
                break

    description_lines: list[str] = []
    ignored_labels = re.compile(
        r"(?i)^\s*(?:project name|project|ten du an|du an|role|position|responsibility|vai tro|chuc vu|"
        r"technologies|technology|tech stack|tools|frameworks|cong nghe|cong nghe su dung|ky thuat|"
        r"description|summary|mo ta|tom tat)\s*[:：-]"
    )
    for line in lines:
        if ignored_labels.match(line):
            # A separately labelled description is included below.
            continue
        if normalize_for_match(line) == normalize_for_match(name):
            continue
        if role and normalize_for_match(line) == normalize_for_match(role):
            continue
        if line in technologies:
            continue
        description_lines.append(clean_value(line))

    description = description_label or " ".join(description_lines)
    description = re.sub(r"\s+", " ", description).strip()

    return {
        "ten_du_an": name,
        "vai_tro": role,
        "cong_nghe_su_dung": technologies,
        "mo_ta": description,
    }


def extract_projects(section_text: str) -> list[dict]:
    results = []
    seen = set()
    for record in split_project_records(section_text):
        project = extract_project_record(record)
        if not any((project["ten_du_an"], project["vai_tro"], project["cong_nghe_su_dung"], project["mo_ta"])):
            continue
        key = normalize_for_match(project["ten_du_an"])
        key = key or normalize_for_match(record)
        if key not in seen:
            seen.add(key)
            results.append(project)
    return results
