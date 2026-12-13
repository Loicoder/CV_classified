import re
import unicodedata

_ZERO_WIDTH = re.compile(r'[\u200b\u200c\u200d\u2060\ufeff]')
_CONTROL = re.compile(r'[\x00-\x08\x0b\x0e-\x1f\x7f]')
_SPACES = re.compile(r'[^\S\n]+')      
_MULTI_BLANK = re.compile(r'\n{2,}')   
_BULLET = re.compile(r'[-*•●▪▫◦‣⁃◆◇]')


def clean_text(raw_text: str) -> str:
    if not raw_text:
        return ""

    text = unicodedata.normalize("NFC", raw_text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n")
    text = _ZERO_WIDTH.sub("", text)
    text = _CONTROL.sub("", text)
    text = _SPACES.sub(" ", text)
    text = _BULLET.sub("-", text)

    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _MULTI_BLANK.sub("\n", text)

    return text.strip()