import unittest
from collections import Counter
from unittest.mock import patch

from .lesson_check import overlap
from .lesson_mix import placement
from .lessons import Pages, check_code, markdown, passages


class LessonsTests(unittest.TestCase):
    def test_mdbook_body_and_setup(self):
        p = Pages()
        p.feed('<nav>links</nav><main><h1 id="test">Borrowing</h1>'
               '<p>A <code>&amp;T</code> reference.</p><pre><pre class="playground">'
               '<code class="language-rust edition2024"><span class="boring">fn main() {</span>\n'
               'let x = &amp;42;\n}</code></pre></pre>'
               '<pre><code class="language-console">ignored</code></pre></main><p>outside</p>')
        self.assertEqual(len(p.blocks), 3)
        self.assertEqual(p.blocks[1][-1], "A &T reference.")
        self.assertEqual(p.blocks[2][-1], "fn main() {\nlet x = &42;\n}")
        self.assertIn("edition2024", p.blocks[2][2])

    def test_excluded_examples(self):
        for f in ("compile_fail", "ignore", "should_panic", "does_not_compile"):
            self.assertEqual(check_code("fn main() {}", {f}, []), "excluded_code")
        self.assertEqual(check_code("unsafe fn run() {}", set(), []), "excluded_code")
        with patch("integrations.rust_agent.apollo.lessons.bounded", return_value=(1,b"",b"error")):
            self.assertEqual(check_code("bad", set(), []), "rejected_by_rustc")

    def test_lists_and_prose(self):
        data = "# Layout\n\nUse a pointer.\n\n```rust ,ignore\nwrong\n```\n```haskell\nother\n```"
        rows = list(markdown("first.md", data))
        for book in ("lists", "nomicon"):
            items = list(passages(book, rows, [], set(), Counter()))
            self.assertEqual(items, [("first.md", "Layout", "Use a pointer.")])

    def test_placement(self):
        self.assertEqual(placement(3, 9), {1,4,7})
        self.assertEqual(len(placement(548,4190)), 548)
        with self.assertRaises(ValueError):
            placement(9,8)

    def test_distinguish_expression_from_prompt(self):
        task = dict(id="square", answer="x * x", prompt="Square x", prefix="fn square")
        self.assertEqual(overlap([b"x*x"], [task]), dict(answer_substrings=["square"],
                                                        prompt_and_prefix=[]))
        self.assertEqual(overlap([b"Squarexfnsquare"], [task])["prompt_and_prefix"], ["square"])
