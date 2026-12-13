"""Extract technical and other skills from CV text."""

from __future__ import annotations

import re

from .common import clean_value, dedupe_preserve_order, normalize_for_match, nonempty_lines, split_inline_items

# Canonical technical term -> aliases. Extend this dictionary for the domain
# and vocabulary found in your own CV dataset.
TECHNICAL_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": ("python",), "Java": ("java",), "JavaScript": ("javascript", "js"),
    "TypeScript": ("typescript", "ts"), "C++": ("c++", "cpp"), "C#": ("c#", "c sharp"),
    "C": ("c language",), "PHP": ("php",), "SQL": ("sql",), "HTML": ("html",),
    "CSS": ("css",), "React": ("react", "react.js", "reactjs"),
    "Angular": ("angular",), "Vue.js": ("vue", "vue.js", "vuejs"),
    "Next.js": ("next.js", "nextjs"), "Node.js": ("node.js", "nodejs"),
    "Express.js": ("express", "express.js", "expressjs"),
    "Django": ("django",), "Flask": ("flask",), "FastAPI": ("fastapi",),
    "Spring Boot": ("spring boot",), "ASP.NET": ("asp.net", "asp net"),
    ".NET": (".net", "dotnet"), "Laravel": ("laravel",),
    "TensorFlow": ("tensorflow",), "PyTorch": ("pytorch",),
    "scikit-learn": ("scikit-learn", "sklearn", "scikit learn"),
    "Pandas": ("pandas",), "NumPy": ("numpy",), "OpenCV": ("opencv",),
    "Git": ("git",), "GitHub": ("github",), "GitLab": ("gitlab",),
    "Docker": ("docker",), "Kubernetes": ("kubernetes", "k8s"),
    "AWS": ("aws", "amazon web services"), "Microsoft Azure": ("azure", "microsoft azure"),
    "Google Cloud": ("google cloud", "gcp"), "Firebase": ("firebase",),
    "MySQL": ("mysql",), "PostgreSQL": ("postgresql", "postgres"),
    "SQLite": ("sqlite",), "MongoDB": ("mongodb",), "Redis": ("redis",),
    "Microsoft SQL Server": ("sql server", "mssql", "microsoft sql server"),
    "Oracle Database": ("oracle database", "oracle db"),
    "REST API": ("rest api", "restful api", "restful services"),
    "GraphQL": ("graphql",), "Linux": ("linux",), "Jira": ("jira",),
    "Figma": ("figma",), "Adobe Photoshop": ("photoshop", "adobe photoshop"),
    "Microsoft Excel": ("excel", "microsoft excel"), "Power BI": ("power bi",),
    "Tableau": ("tableau",), "Selenium": ("selenium",), "Cypress": ("cypress",),
    "Postman": ("postman",), "JUnit": ("junit",), "Pytest": ("pytest",),
    "Android": ("android",), "Flutter": ("flutter",), "Unity": ("unity",),
    "Godot": ("godot",), "Unreal Engine": ("unreal engine",),
}

OTHER_SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Communication": ("communication", "communication skills", "giao tiep"),
    "Teamwork": ("teamwork", "team work", "working in a team", "lam viec nhom"),
    "Leadership": ("leadership", "team leadership", "lanh dao"),
    "Problem-solving": ("problem solving", "problem-solving", "giai quyet van de"),
    "Critical thinking": ("critical thinking", "tu duy phan bien"),
    "Time management": ("time management", "quan ly thoi gian"),
    "Adaptability": ("adaptability", "flexibility", "thich nghi"),
    "Creativity": ("creativity", "creative thinking", "sang tao"),
    "Presentation": ("presentation", "presentation skills", "thuyet trinh"),
    "Negotiation": ("negotiation", "dam phan"),
    "Customer service": ("customer service", "cham soc khach hang"),
    "Project management": ("project management", "quan ly du an"),
    "Analytical thinking": ("analytical thinking", "analytical skills", "tu duy phan tich"),
    "Research": ("research", "research skills", "nghien cuu"),
    "Attention to detail": ("attention to detail", "detail-oriented", "chú ý đến chi tiết"),
}

# Programming languages belong in ngon_ngu_lap_trinh, not ky_nang.
_LANGUAGE_NAMES = {
    "python", "java", "javascript", "typescript", "c++", "c#", "c", "php", "ruby",
    "go", "rust", "swift", "kotlin", "dart", "r", "matlab", "scala", "perl",
    "objective-c", "visual basic", "assembly", "sql",
}


def _compile_alias_map(alias_map: dict[str, tuple[str, ...]]):
    result = []
    for canonical, aliases in alias_map.items():
        for alias in sorted(aliases, key=len, reverse=True):
            normalized = normalize_for_match(alias)
            escaped = re.escape(normalized).replace(r"\ ", r"\s+")
            if normalized == "c":
                pattern = re.compile(r"(?<![a-z0-9])c(?![a-z0-9+#])")
            else:
                pattern = re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])")
            result.append((canonical, pattern))
    return result


_TECH_PATTERNS = _compile_alias_map(TECHNICAL_SKILL_ALIASES)
_OTHER_PATTERNS = _compile_alias_map(OTHER_SKILL_ALIASES)


def _find_known_terms(text: str, compiled_patterns) -> list[str]:
    normalized = normalize_for_match(text)
    hits: list[tuple[int, str]] = []
    for canonical, pattern in compiled_patterns:
        match = pattern.search(normalized)
        if match:
            hits.append((match.start(), canonical))
    hits.sort(key=lambda item: item[0])
    return dedupe_preserve_order(value for _, value in hits)


def find_known_technical_terms(text: str) -> list[str]:
    """Public helper also used by project extraction."""
    return _find_known_terms(text, _TECH_PATTERNS)


def _extract_explicit_items(section_text: str) -> list[str]:
    """Extract short bullet/list values, including terms absent from aliases."""
    if not section_text:
        return []

    items: list[str] = []
    for line in nonempty_lines(section_text):
        # For labelled lines, keep only the value after the label.
        if ":" in line or "：" in line:
            left, right = re.split(r"[:：]", line, maxsplit=1)
            if len(left.split()) <= 5:
                line = right
        for item in split_inline_items(line):
            item = clean_value(item).strip(" .")
            normalized = normalize_for_match(item)
            if not item or len(item) > 80 or len(item.split()) > 8:
                continue
            if re.search(r"\b(?:19|20)\d{2}\b", item):
                continue
            if normalized in {"skills", "technical skills", "soft skills", "other skills", "ky nang", "ky nang khac"}:
                continue
            # Sentences are more likely to be descriptions than skill names.
            if item.endswith((".", "!", "?")) or len(item.split()) > 6:
                continue
            items.append(item)
    return dedupe_preserve_order(items)


def extract_technical_skills(section_text: str = "", full_text: str = "") -> list[str]:
    """Extract technical skills from the skills section and known terms in the CV.

    Unknown short values are retained only when they appear in the explicit
    technical-skills section. The optional full_text scan uses the dictionary
    only, reducing noise from project/experience descriptions.
    """
    explicit = _extract_explicit_items(section_text)
    known = find_known_technical_terms(section_text + "\n" + full_text)
    results = dedupe_preserve_order(known + explicit)
    return [item for item in results if normalize_for_match(item) not in _LANGUAGE_NAMES]


def extract_other_skills(section_text: str = "") -> list[str]:
    known = _find_known_terms(section_text, _OTHER_PATTERNS)
    explicit = _extract_explicit_items(section_text)
    return dedupe_preserve_order(known + explicit)


def extract_skills(
    technical_section_text: str = "",
    other_section_text: str = "",
    full_text: str = "",
) -> dict[str, list[str]]:
    """Return the two skill fields expected by the project's JSON schema."""
    return {
        "ky_nang": extract_technical_skills(technical_section_text, full_text),
        "ky_nang_khac": extract_other_skills(other_section_text),
    }
