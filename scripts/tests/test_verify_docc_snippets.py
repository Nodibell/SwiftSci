import importlib.util
from pathlib import Path
import tempfile
import unittest


spec = importlib.util.spec_from_file_location(
    "verify_docc_snippets", Path(__file__).resolve().parents[1] / "verify_docc_snippets.py"
)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


ARTICLE = """# Title

<!-- docc-snippet-article-setup
let shared = 1
-->
```swift
let a = shared
```

<!-- docc-snippet-setup
let local = 2
-->
```swift
struct Box { let v: Int }
let b = Box(v: local)
```

<!-- docc-snippet: skip (internal excerpt) -->
```swift
this is not swift
```

```text
not collected
```
"""


class SnippetCollectionTests(unittest.TestCase):
    def collect(self, text):
        with tempfile.TemporaryDirectory() as root:
            catalog = Path(root, "Sources", "Demo", "Demo.docc")
            catalog.mkdir(parents=True)
            Path(catalog, "Article.md").write_text(text, encoding="utf-8")
            return checker.collect("", root=root)

    def test_setups_skips_and_line_origins(self):
        snippets = self.collect(ARTICLE)
        self.assertEqual(len(snippets), 2)
        first, second = snippets
        self.assertEqual([t for t, _ in first["lines"]], ["let shared = 1", "let a = shared"])
        self.assertEqual(first["lines"][1][1], 7)
        texts = [t for t, _ in second["lines"]]
        self.assertEqual(texts, ["let shared = 1", "let local = 2", "struct Box { let v: Int }", "let b = Box(v: local)"])
        self.assertEqual(second["file"], "Sources/Demo/Demo.docc/Article.md")

    def test_block_setup_applies_to_next_block_only(self):
        text = "<!-- docc-snippet-setup\nlet x = 1\n-->\n```swift\nx\n```\n\n```swift\ny\n```\n"
        snippets = self.collect(text)
        self.assertEqual([t for t, _ in snippets[0]["lines"]], ["let x = 1", "x"])
        self.assertEqual([t for t, _ in snippets[1]["lines"]], ["y"])

    def test_type_declarations_are_lifted_to_file_scope(self):
        imports, lifted, body = checker.split_file_scope([
            ("import Foundation", 1),
            ("struct Box {", 2),
            ("    let v: Int", 3),
            ("}", 4),
            ("let b = Box(v: 1)", 5),
            ("    struct Nested {}", 6),
        ])
        self.assertEqual(imports, ["import Foundation"])
        self.assertEqual([line for _, line in lifted], [2, 3, 4])
        self.assertEqual([line for _, line in body], [5, 6])


if __name__ == "__main__":
    unittest.main()
