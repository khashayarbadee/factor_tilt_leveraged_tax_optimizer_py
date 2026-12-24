"""The guide to the settings names every setting, and only settings that exist."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_every_setting_is_in_the_guide():
    settings = set(json.loads((ROOT / "src/talsopt/config_spec.json").read_text(encoding="utf-8")))
    guide = (ROOT / "docs/settings.md").read_text(encoding="utf-8")
    rows = [line for line in guide.splitlines() if line.startswith("| `")]
    named = {key for row in rows for key in re.findall(r"`([a-z_]+\.[a-z_]+)`", row.split("|")[1])}
    assert named == settings
