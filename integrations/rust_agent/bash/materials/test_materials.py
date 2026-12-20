import unittest

from .build import BLOCKED, HANDBOOK, sections, tldr


class Materials(unittest.TestCase):
    def test_sections_do_not_split_code_comments(self):
        guide = "# Loops\n\n```bash\n# comment\nfor x in a b; do echo \"$x\"; done\n```\n# Afterword\nignore"
        self.assertEqual(list(sections(guide, HANDBOOK)), [guide.split("# Afterword")[0].strip()])

    def test_tldr_filters_at_example_boundaries(self):
        text = "# find\n\n- List files:\n\n`find . -type f`\n\n- Disallowed:\n\n`find . -delete`"
        result, = tldr(text)
        self.assertIn("find . -type f", result)
        self.assertNotIn("Disallowed", result)

    def test_exclusions(self):
        for label in ("sudo", "example.py", "Terminal-Bench", ".bashrc", "password"):
            self.assertRegex(label, BLOCKED)
        self.assertNotRegex("git status --short", BLOCKED)
