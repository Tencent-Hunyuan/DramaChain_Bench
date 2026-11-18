"""Dependency-free .docx → plain-text extraction.

A ``.docx`` file is a ZIP archive whose main body lives in
``word/document.xml``. Paragraph text is split across ``<w:t>`` runs inside
``<w:p>`` paragraph elements. We intentionally avoid a third-party dependency
(``python-docx``) so the web backend can parse uploads with only the standard
library — robust in a shared/locked environment.

Public entry: ``extract_docx_text(data) -> str``.
"""

from __future__ import annotations

import io
import re
import zipfile
from xml.etree import ElementTree as ET

# WordprocessingML namespace
_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_W = f"{{{_W_NS}}}"


class DocxParseError(ValueError):
    """Raised when the uploaded bytes are not a readable .docx document."""


def _paragraph_text(p: ET.Element) -> str:
    """Concatenate all text inside one ``<w:p>`` paragraph.

    Handles ``<w:t>`` (text), ``<w:tab>`` (→ tab) and ``<w:br>`` / ``<w:cr>``
    (→ newline) so the visual line structure of the source is preserved.
    """
    parts: list[str] = []
    for node in p.iter():
        tag = node.tag
        if tag == f"{_W}t":
            parts.append(node.text or "")
        elif tag == f"{_W}tab":
            parts.append("\t")
        elif tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
    return "".join(parts)


def extract_docx_text(data: bytes) -> str:
    """Extract readable plain text from raw ``.docx`` bytes.

    Returns the document text with paragraphs separated by newlines. Raises
    :class:`DocxParseError` if the bytes are not a valid docx package.
    """
    if not data:
        raise DocxParseError("空文件")
    try:
        zf = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as e:
        raise DocxParseError(f"不是有效的 .docx 文件（无法解压）：{e}") from e

    with zf:
        try:
            xml_bytes = zf.read("word/document.xml")
        except KeyError as e:
            raise DocxParseError("缺少 word/document.xml，可能不是 Word 文档") from e

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as e:
        raise DocxParseError(f"document.xml 解析失败：{e}") from e

    lines: list[str] = []
    for p in root.iter(f"{_W}p"):
        lines.append(_paragraph_text(p))

    text = "\n".join(lines)
    # Normalise excessive blank lines (3+ → 2) and trailing whitespace.
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
