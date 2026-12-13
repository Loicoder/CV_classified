"""Extract programming languages from a CV section using aliases."""

from __future__ import annotations

import re

from .common import dedupe_preserve_order, normalize_for_match

# Canonical name -> names/abbreviations commonly found in CVs.
PROGRAMMING_LANGUAGE_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("python", "python 3", "py"),
    "Java": ("java",),
    "JavaScript": ("javascript", "js", "ecmascript"),
    "TypeScript": ("typescript", "ts"),
    "C++": ("c++", "cpp", "c plus plus"),
    "C#": ("c#", "c sharp", "c-sharp"),
    "C": ("c", "c language"),
    "PHP": ("php",),
    "Ruby": ("ruby",),
    "Go": ("golang", "go language"),
    "Rust": ("rust",),
    "Swift": ("swift",),
    "Kotlin": ("kotlin",),
    "Dart": ("dart",),
    "R": ("r language",),
    "MATLAB": ("matlab",),
    "Scala": ("scala",),
    "Perl": ("perl",),
    "Objective-C": ("objective-c", "objective c"),
    "Visual Basic": ("visual basic", "vb.net", "vb net"),
    "Assembly": ("assembly", "asm"),
    "SQL": ("sql", "structured query language"),
}


def _alias_pattern(alias: str) -> re.Pattern[str]:
    normalized = normalize_for_match(alias)
    escaped = re.escape(normalized).replace(r"\ ", r"\s+")
    # C must not be matched as the prefix of C++ or C#.
    if normalized == "c":
        return re.compile(r"(?<![a-z0-9])c(?![a-z0-9+#])", re.IGNORECASE)
    return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", re.IGNORECASE)


_COMPILED_ALIASES = {
    canonical: [(_alias_pattern(alias), alias) for alias in aliases]
    for canonical, aliases in PROGRAMMING_LANGUAGE_ALIASES.items()
}


def extract_programming_languages(section_text: str) -> list[str]:
    """Return recognized programming languages in first-appearance order.

    The function intentionally returns canonical names only. Unknown words are
    ignored rather than guessed to be programming languages.
    """
    if not section_text:
        return []

    normalized = normalize_for_match(section_text)
    found: list[tuple[int, str]] = []

    for canonical, aliases in _COMPILED_ALIASES.items():
        positions = [match.start() for pattern, _ in aliases for match in pattern.finditer(normalized)]
        if positions:
            found.append((min(positions), canonical))

    found.sort(key=lambda item: item[0])
    return dedupe_preserve_order(name for _, name in found)


# Short alias for integration code that uses the schema field name.
def extract_ngon_ngu_lap_trinh(section_text: str) -> list[str]:
    return extract_programming_languages(section_text)
