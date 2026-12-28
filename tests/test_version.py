import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return (ROOT / path).read_text(encoding="utf-8")


class Version(unittest.TestCase):
    """install.sh refuses a release whose tag and reported version differ."""

    def setUp(self):
        self.version = re.search(r'^VERSION = "(.+)"$', read("lib/mlpipeline_csv.py"), re.M)[1]

    def test_every_manifest_agrees(self):
        self.assertEqual(re.search(r'^version = "(.+)"$', read("pyproject.toml"), re.M)[1], self.version)
        self.assertEqual(re.search(r"^release=v(.+)$", read("install.sh"), re.M)[1], self.version)
        for path in (".claude-plugin/plugin.json", ".codex-plugin/plugin.json"):
            self.assertEqual(json.loads(read(path))["version"], self.version, path)
        for plugin in json.loads(read(".claude-plugin/marketplace.json"))["plugins"]:
            self.assertEqual(plugin["version"], self.version)

    def test_install_commands_point_at_this_release(self):
        pinned = r"githubusercontent\.com/jananthan30/ml-pipeline/v([\d.]+)/|ml-pipeline@v([\d.]+)|blob/v([\d.]+)/install\.sh"
        for path in ("README.md", "GUIDE.md", "docs/index.html"):
            found = {a or b or c for a, b, c in re.findall(pinned, read(path))}
            self.assertEqual(found, {self.version}, path)


if __name__ == "__main__":
    unittest.main()
