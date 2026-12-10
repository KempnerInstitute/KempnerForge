"""The layout that installs the repository's Claude Code plugin (#234).

``/plugin marketplace add /abs/path/to/KempnerForge`` reads ``.claude-plugin/marketplace.json``
at the repository root, and ``/plugin install kempnerforge@kempnerforge`` installs the entry of
that name from the directory its ``source`` names. That directory holds the plugin's own
manifest, ``.claude-plugin/plugin.json``, and one ``skills/<name>/SKILL.md`` per skill. The
plugin's version is set in ``plugin.json`` alone, since Claude Code takes that value when the
marketplace entry sets one too. Each install line in the docs names a listed plugin, as
``<plugin>@kempnerforge`` or as ``<plugin> --marketplace <source>``, after any flags that take a
value.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
MARKETPLACE = ROOT / ".claude-plugin" / "marketplace.json"
INSTALL_PAGES = ("docs/claude-ready.md", "README.md", "kempnerforge/README.md")
INSTALL = re.compile(
    r"(?:/|\bclaude )plugin (?:install|i) (?:-\S+ \S+ )*"
    r"([\w.][\w.-]*)(?:@([\w.-]+)| --marketplace )"
)


def _marketplace() -> dict:
    """The repository's marketplace file, parsed."""
    return json.loads(MARKETPLACE.read_text())


def _plugin_dir(entry: dict) -> Path:
    """The directory that a marketplace entry's relative ``source`` names."""
    return (ROOT / entry["source"]).resolve()


def _manifest(entry: dict) -> dict:
    """The ``plugin.json`` of the plugin that a marketplace entry lists."""
    return json.loads((_plugin_dir(entry) / ".claude-plugin" / "plugin.json").read_text())


class TestMarketplace:
    def test_the_marketplace_file_lists_the_plugin(self):
        market = _marketplace()
        assert market["name"] == "kempnerforge"
        assert market["owner"]["name"]
        assert "kempnerforge" in {entry["name"] for entry in market["plugins"]}

    def test_each_entry_names_a_directory_that_holds_a_plugin_manifest(self):
        for entry in _marketplace()["plugins"]:
            assert entry["source"].startswith("./")
            assert ".." not in Path(entry["source"]).parts
            plugin = _plugin_dir(entry)
            assert plugin.is_relative_to(ROOT) and plugin.is_dir()
            assert (plugin / ".claude-plugin" / "plugin.json").is_file()

    def test_each_entry_name_is_its_manifest_name(self):
        for entry in _marketplace()["plugins"]:
            assert _manifest(entry)["name"] == entry["name"]

    def test_the_version_is_set_in_the_manifest_alone(self):
        for entry in _marketplace()["plugins"]:
            assert "version" not in entry
            assert _manifest(entry)["version"]


class TestSkills:
    def test_each_skill_directory_holds_a_skill_file(self):
        for entry in _marketplace()["plugins"]:
            skills = [path for path in (_plugin_dir(entry) / "skills").iterdir() if path.is_dir()]
            assert skills
            assert sorted(path.name for path in skills if not (path / "SKILL.md").is_file()) == []


class TestInstallLine:
    @pytest.mark.parametrize("page", INSTALL_PAGES)
    def test_the_page_installs_a_listed_plugin_from_this_marketplace(self, page):
        market = _marketplace()
        names = {entry["name"] for entry in market["plugins"]}
        installs = INSTALL.findall((ROOT / page).read_text())
        assert installs
        stray = {(name, at) for name, at in installs if name not in names}
        stray |= {(name, at) for name, at in installs if at not in ("", market["name"])}
        assert sorted(stray) == []
