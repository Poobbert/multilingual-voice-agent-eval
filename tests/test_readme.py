"""The README's own promises: its links lead somewhere, it types no rate, and the name in
it is the one in the license and in the package's metadata."""

import re
import tomllib

from asr_eval import settings

ROOT = settings.PROJECT_ROOT
README = (ROOT / "README.md").read_text(encoding="utf-8")
LINK = re.compile(r"\]\(([^)\s]+)\)")


def heading_anchors(markdown: str) -> set[str]:
    """Each heading as GitHub links to it: lowercase, punctuation dropped, spaces as hyphens."""
    anchors = set()
    for line in markdown.splitlines():
        if line.startswith("#"):
            title = line.lstrip("#").strip().lower()
            anchors.add(re.sub(r"[^\w\- ]", "", title).replace(" ", "-"))
    return anchors


def test_heading_anchors_follow_github():
    text = "# Title\n## 6. Code-switching and language detection\n### What is built, and why\n"
    assert heading_anchors(text) == {
        "title",
        "6-code-switching-and-language-detection",
        "what-is-built-and-why",
    }


def test_every_relative_link_in_the_readme_leads_to_a_file_and_a_heading():
    links = [link for link in LINK.findall(README) if not link.startswith(("http://", "https://"))]
    assert links, "the README links to the report's sections"
    for link in links:
        path, _, anchor = link.partition("#")
        target = ROOT / path if path else ROOT / "README.md"
        assert target.is_file(), link
        if anchor:
            assert anchor in heading_anchors(target.read_text(encoding="utf-8")), link


def test_each_finding_links_to_a_section_of_the_report():
    findings = [line for line in README.splitlines() if re.match(r"\d\. \*\*", line)]
    assert 3 <= len(findings) <= 4
    for finding in findings:
        assert re.search(r"\]\(docs/REPORT\.md#[\w-]+\)", finding), finding[:60]


def test_every_percentage_in_the_readme_is_in_the_report():
    """A rate in the README is copied from docs/REPORT.md, which `make report` computes: the
    README adds no number of its own. Each percentage has to stand in the report, and where
    its README line names slices, on a report line about one of those slices."""
    report = (ROOT / "docs" / "REPORT.md").read_text(encoding="utf-8").splitlines()

    def holds(line: str, number: str) -> bool:
        return re.search(rf"(?<![\d.]){re.escape(number)}(?![\d.])", line) is not None

    checked = 0
    for line in README.splitlines():
        numbers = re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)\s?%", line)
        slices = [name for name in re.findall(r"`([^`\s]+)`", line) if "/" in name]
        for number in numbers:
            about = [row for row in report if any(f"`{name}`" in row for name in slices)]
            assert any(holds(row, number) for row in about or report), (number, line[:80])
            checked += 1
    assert checked >= 8, "the findings quote the report's rates"
    assert "docs/figures/headline.svg" in README


def test_one_name_in_the_readme_the_license_and_the_package():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    (author,) = project["authors"]
    license_text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert project["license"] == "MIT" and license_text.startswith("MIT License")
    assert f"Copyright (c) 2026 {author['name']}" in license_text
    assert author["name"] in README
    assert author["email"].endswith("@users.noreply.github.com")
    for path in project["license-files"]:
        assert (ROOT / path).is_file(), path
