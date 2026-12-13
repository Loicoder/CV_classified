
from collections import defaultdict
from .section_detection import match_section_heading


TARGET_SECTIONS = [
    "thong_tin_ca_nhan",
    "hoc_van",
    "ngon_ngu_lap_trinh",
    "ky_nang",
    "ky_nang_khac",
    "chung_chi",
    "kinh_nghiem",
    "du_an",
]


def split_sections(cleaned_text: str) -> dict:
    sections = {
        name: [] for name in TARGET_SECTIONS
    }

    # Lưu các section không có key tương ứng trong schema
    unmapped_sections = defaultdict(list)

    # Lưu riêng các heading gộp nhiều section
    combined_sections = []

    # Nội dung xuất hiện trước heading đầu tiên
    preamble = []

    current_section = None
    current_unmapped = None
    current_combined = None

    for line in cleaned_text.splitlines():
        line = line.strip()

        if not line:
            continue

        heading = match_section_heading(line)

        if heading is not None:
            kind = heading["kind"]

            # Kết thúc section cũ và bắt đầu section mới
            current_section = None
            current_unmapped = None
            current_combined = None

            if kind == "target":
                current_section = heading["section"]

            elif kind == "boundary_only":
                current_unmapped = heading["section"]

            elif kind == "combined":
                current_combined = {
                    "sections": heading["sections"],
                    "content": []
                }
                combined_sections.append(current_combined)

            # Bỏ qua contextual vì chưa đủ chắc chắn
            continue

        # Gom nội dung vào section hiện tại
        if current_section is not None:
            sections[current_section].append(line)

        elif current_unmapped is not None:
            unmapped_sections[current_unmapped].append(line)

        elif current_combined is not None:
            current_combined["content"].append(line)

        else:
            preamble.append(line)

    # Ghép các dòng thành văn bản
    sections = {
        name: "\n".join(lines)
        for name, lines in sections.items()
    }

    unmapped_sections = {
        name: "\n".join(lines)
        for name, lines in unmapped_sections.items()
    }

    return {
        "sections": sections,
        "unmapped_sections": unmapped_sections,
        "combined_sections": combined_sections,
        "preamble": "\n".join(preamble)
    }
