"""Automated WCAG/HTML accessibility lint check for the web frontend."""

from __future__ import annotations

import re
import sys
from html.parser import HTMLParser
from pathlib import Path


class AccessibilityHTMLChecker(HTMLParser):
    """Inspect semantic landmarks, form labels, live regions, and heading structure."""

    def __init__(self) -> None:
        super().__init__()
        self.tags_seen: set[str] = set()
        self.has_lang = False
        self.has_skip_link = False
        self.has_aria_live = False
        self.labels_for: set[str] = set()
        self.inputs_requiring_label: list[str] = []
        self.images_missing_alt: list[str] = []
        self.h1_count = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags_seen.add(tag)
        attr_map = {k: (v or "") for k, v in attrs}

        if tag == "html" and attr_map.get("lang"):
            self.has_lang = True
        if tag == "a" and attr_map.get("class") == "skip-link":
            self.has_skip_link = True
        if attr_map.get("aria-live") in ("polite", "assertive"):
            self.has_aria_live = True
        if tag == "h1":
            self.h1_count += 1
        if tag == "label" and attr_map.get("for"):
            self.labels_for.add(attr_map["for"])
        if tag == "input" and attr_map.get("type") not in ("hidden", "submit", "button"):
            input_id = attr_map.get("id", "")
            # Allow inputs wrapped directly inside a <label> or carrying aria-label
            if input_id and not attr_map.get("aria-label") and attr_map.get("type") != "checkbox":
                self.inputs_requiring_label.append(input_id)
        if tag == "img" and "alt" not in attr_map:
            self.images_missing_alt.append(attr_map.get("src", "<img without src>"))


def run_accessibility_checks(static_dir: Path) -> list[str]:
    """Return list of accessibility violations (empty list means all checks passed)."""
    errors: list[str] = []
    html_path = static_dir / "index.html"
    css_path = static_dir / "styles.css"

    html_text = html_path.read_text(encoding="utf-8")
    css_text = css_path.read_text(encoding="utf-8")

    checker = AccessibilityHTMLChecker()
    checker.feed(html_text)

    for landmark in ("header", "main", "footer"):
        if landmark not in checker.tags_seen:
            errors.append(f"Missing semantic <{landmark}> landmark")
    if not checker.has_lang:
        errors.append("<html> element missing lang attribute")
    if not checker.has_skip_link:
        errors.append("Missing skip-to-main navigation link")
    if not checker.has_aria_live:
        errors.append("Missing aria-live status region")
    if checker.h1_count != 1:
        errors.append(f"Expected exactly 1 <h1> heading, found {checker.h1_count}")
    for input_id in checker.inputs_requiring_label:
        if input_id not in checker.labels_for:
            errors.append(f"Input #{input_id} lacks an explicit <label for='{input_id}'>")
    if checker.images_missing_alt:
        errors.append(f"Images missing alt attribute: {checker.images_missing_alt}")
    if ":focus-visible" not in css_text:
        errors.append("CSS missing :focus-visible keyboard focus indicator")
    if not re.search(r'class="legend"', html_text):
        errors.append("Missing non-color-only symbol legend")

    return errors


def main() -> int:
    """CLI entrypoint for automated accessibility audit."""
    static_dir = Path(__file__).resolve().parent.parent / "src" / "disaster_response" / "static"
    violations = run_accessibility_checks(static_dir)
    if violations:
        for item in violations:
            print(f"FAIL: {item}", file=sys.stderr)
        return 1
    print("PASS: All automated accessibility checks succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
