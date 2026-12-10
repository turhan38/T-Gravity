# Zero-dependency HTML & CSS validator using Python stdlib html.parser
import re
from html.parser import HTMLParser
from typing import Any

from src.tools.validators.base import BaseFileValidator

HTML_VOID_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)

STYLE_BLOCK_PATTERN = re.compile(r"<style\b[^>]*>(.*?)</style>", re.IGNORECASE | re.DOTALL)
HTML_TAG_IN_CSS_PATTERN = re.compile(r"<\s*(?:h[1-6]|div|p|span|section|header|footer|body|html|nav|ul|li|a|img)\b", re.IGNORECASE)


def _checkCssBracesAndComments(cssText: str, lineOffset: int = 0) -> tuple[list[str], list[str]]:
    """Checks CSS brace balance, unclosed comments, and accidental HTML tags inside CSS."""
    issues: list[str] = []
    warnings: list[str] = []

    if HTML_TAG_IN_CSS_PATTERN.search(cssText):
        issues.append(f"Line {lineOffset + 1}: HTML markup detected inside CSS/style block.")

    inComment = False
    inQuote = ""
    escaped = False
    braceDepth = 0
    lineNo = lineOffset + 1
    i = 0
    n = len(cssText)

    while i < n:
        ch = cssText[i]
        nxt = cssText[i + 1] if i + 1 < n else ""

        if ch == "\n":
            lineNo += 1
            escaped = False
            i += 1
            continue

        if inComment:
            if ch == "*" and nxt == "/":
                inComment = False
                i += 2
                continue
            i += 1
            continue

        if inQuote:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == inQuote:
                inQuote = ""
            i += 1
            continue

        if ch == "/" and nxt == "*":
            inComment = True
            i += 2
            continue
        if ch in ('"', "'"):
            inQuote = ch
            i += 1
            continue
        if ch == "{":
            braceDepth += 1
        elif ch == "}":
            braceDepth -= 1
            if braceDepth < 0:
                issues.append(f"Line {lineNo}: Unexpected closing '}}' in CSS.")
                braceDepth = 0
        i += 1

    if inComment:
        issues.append(f"Line {lineNo}: Unclosed CSS comment '/*'.")
    if braceDepth > 0:
        issues.append(f"Line {lineNo}: Unclosed CSS block ({braceDepth} missing '}}').")

    return (issues, warnings)


class _StrictHtmlTagChecker(HTMLParser):
    """Lightweight HTML tag-balance checker ignoring void tags and raw text elements."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[tuple[str, int]] = []
        self.warnings: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        _ = attrs
        lower = tag.lower()
        if lower not in HTML_VOID_TAGS:
            lineNo, _ = self.getpos()
            self.stack.append((lower, lineNo))

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in HTML_VOID_TAGS:
            return
        lineNo, _ = self.getpos()
        if not self.stack:
            self.warnings.append(f"Line {lineNo}: Unexpected closing tag '</{lower}>'.")
            return
        if self.stack[-1][0] == lower:
            self.stack.pop()
            return
        # Recover if matching open tag exists deeper in stack
        for idx in range(len(self.stack) - 1, -1, -1):
            if self.stack[idx][0] == lower:
                unclosed = self.stack[idx + 1 :]
                self.stack = self.stack[:idx]
                for openTag, openLine in unclosed:
                    self.warnings.append(f"Line {openLine}: Unclosed '<{openTag}>' before '</{lower}>' on line {lineNo}.")
                return
        self.warnings.append(f"Line {lineNo}: Mismatched closing tag '</{lower}>'.")


class HtmlCssValidator(BaseFileValidator):
    """Validates HTML and CSS files for broken style blocks, unbalanced braces, and mismatched tags."""

    def supports(self, relPath: str) -> bool:
        lower = (relPath or "").lower()
        return lower.endswith((".html", ".htm", ".css"))

    def validate(self, relPath: str, codeText: str) -> dict[str, Any]:
        lower = (relPath or "").lower()
        if lower.endswith(".css"):
            issues, warnings = _checkCssBracesAndComments(codeText, lineOffset=0)
            if issues:
                return {
                    "isValid": False,
                    "issues": issues[:6],
                    "warnings": warnings[:6],
                    "summary": f"❌ CSS syntax error ({'; '.join(issues[:3])}) — please fix it.",
                }
            return {
                "isValid": True,
                "issues": [],
                "warnings": warnings[:6],
                "summary": "✅ CSS syntax verified.",
            }

        # HTML validation: check embedded <style> blocks + tag balance
        issues: list[str] = []
        warnings: list[str] = []

        for match in STYLE_BLOCK_PATTERN.finditer(codeText):
            styleStartLine = codeText[: match.start(1)].count("\n")
            cssIssues, cssWarns = _checkCssBracesAndComments(match.group(1), lineOffset=styleStartLine)
            issues.extend(cssIssues)
            warnings.extend(cssWarns)

        parser = _StrictHtmlTagChecker()
        try:
            parser.feed(codeText)
            parser.close()
        except Exception as err:
            issues.append(f"HTML parse error: {err}")

        warnings.extend(parser.warnings)
        for openTag, openLine in parser.stack[:4]:
            if openTag not in ("html", "head", "body"):
                warnings.append(f"Line {openLine}: Unclosed '<{openTag}>' tag.")

        if issues:
            return {
                "isValid": False,
                "issues": issues[:6],
                "warnings": warnings[:6],
                "summary": f"❌ HTML/CSS syntax error ({'; '.join(issues[:3])}) — please fix it.",
            }

        if warnings:
            return {
                "isValid": True,
                "issues": [],
                "warnings": warnings[:6],
                "summary": "⚠️ HTML valid, but possible markup warnings: " + "; ".join(warnings[:3]),
            }

        return {
            "isValid": True,
            "issues": [],
            "warnings": [],
            "summary": "✅ HTML/CSS syntax verified.",
        }
