#!/usr/bin/env python3
"""Type-check every ```swift code block in the DocC catalogs against the current SwiftSci sources.

Each block becomes `enum Snippet_<n> { static func run() async throws { ... } }` in a generated package that
depends on SwiftSci by path. Top-level `import`, `extension`, `protocol`, `@main`-free type declarations that need
file scope are lifted out of the function body. `swift build` then type-checks all blocks; compiler errors are
mapped back to `<article>.md:<line>`.

A block can opt out with an HTML comment on the line directly above the fence:

    <!-- docc-snippet: skip (reason) -->

Use this only for deliberately partial code (for example a protocol requirement listing), never to hide an API
mismatch.

Blocks that continue earlier ones can declare the values they rely on in a hidden setup comment. DocC does not
render HTML comments, so readers see only the block itself:

    <!-- docc-snippet-setup
    let training = try PreparedSupervisedBatch(...)
    -->
    ```swift
    ...
    ```

`docc-snippet-setup` applies to the next block only; `docc-snippet-article-setup` applies to every later block in
the same article. Setup code is type-checked too, so it must use real APIs. Snippets are only type-checked, never
run, so a setup may declare a value the application or framework supplies at runtime with
`let pool: CoreMLMatrixPool = placeholder()`. Prefer real construction whenever it is short. The generated package
also defines the conventional `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, and `y_test` row arrays and a
`df: DataFrame`. Usage:

    python3 scripts/verify_docc_snippets.py [--keep] [--filter SwiftLLM]
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_MARK = re.compile(r"<!--\s*docc-snippet:\s*skip\b")
FILE_SCOPE = re.compile(r"^(?:@\w+(?:\([^)]*\))?\s+)*(?:public\s+|private\s+|fileprivate\s+|internal\s+)?"
                        r"(?:(?:final\s+)?(?:struct|class|enum|actor)\s+\w+|extension|protocol|precedencegroup|"
                        r"infix operator|prefix operator|postfix operator)\b"
                        r"|^(?:public|open)\s+")
MODULES = [
    "SwiftDataFrame", "SwiftStats", "SwiftPreprocessing", "SwiftML", "SwiftCluster", "SwiftNLP",
    "SwiftOptimize", "SwiftForecast", "SwiftLLM", "SwiftExplain", "SwiftVisualization", "SwiftSafeTensors", "SwiftVision",
    "SwiftYOLO", "SwiftDatabase", "SwiftAgent", "SwiftWorkflow",
]
EXTRA_IMPORTS = ["Foundation", "MLX", "MLXNN", "CoreGraphics", "SwiftUI", "CoreML", "Accelerate"]


SETUP_OPEN = re.compile(r"^\s*<!--\s*docc-snippet-(article-)?setup\b(.*)$")


def collect(filter_text, root=ROOT):
    snippets = []
    for module in sorted(os.listdir(os.path.join(root, "Sources"))):
        catalog = os.path.join(root, "Sources", module, f"{module}.docc")
        if not os.path.isdir(catalog):
            continue
        for dirpath, _, files in os.walk(catalog):
            for name in sorted(files):
                if not name.endswith(".md"):
                    continue
                path = os.path.join(dirpath, name)
                rel = os.path.relpath(path, root)
                if filter_text and filter_text not in rel:
                    continue
                lines = open(path, encoding="utf-8").read().split("\n")
                article_setup, block_setup = [], []
                i = 0
                while i < len(lines):
                    stripped = lines[i].strip()
                    opened = SETUP_OPEN.match(lines[i])
                    if opened:
                        code = []
                        rest = opened.group(2)
                        k = i
                        if "-->" in rest:
                            code.append((rest.split("-->")[0], k + 1))
                        else:
                            if rest.strip():
                                code.append((rest, k + 1))
                            k += 1
                            while k < len(lines) and "-->" not in lines[k]:
                                code.append((lines[k], k + 1))
                                k += 1
                            if k < len(lines) and lines[k].split("-->")[0].strip():
                                code.append((lines[k].split("-->")[0], k + 1))
                        if opened.group(1):
                            article_setup.extend(code)
                        else:
                            block_setup = code
                        i = k + 1
                        continue
                    if stripped.startswith("```swift"):
                        skip = i > 0 and SKIP_MARK.search(lines[i - 1]) is not None
                        start = i + 1
                        j = start
                        while j < len(lines) and lines[j].strip() != "```":
                            j += 1
                        if not skip:
                            body = [(text, start + 1 + n) for n, text in enumerate(lines[start:j])]
                            snippets.append({"file": rel, "line": start + 1,
                                             "lines": article_setup + block_setup + body})
                        block_setup = []
                        i = j + 1
                    else:
                        if stripped:
                            block_setup = []
                        i += 1
    return snippets


def split_file_scope(body):
    """Splits `(text, articleLine)` pairs into (imports, file-scope lines, function-body lines)."""
    imports, lifted, rest = [], [], []
    i = 0
    while i < len(body):
        line = body[i][0]
        stripped = line.strip()
        if re.match(r"^(@testable\s+)?import\s+\w+", stripped):
            imports.append(stripped)
            i += 1
            continue
        if FILE_SCOPE.match(stripped) and not line[:1].isspace():
            depth, block = 0, []
            while i < len(body):
                block.append(body[i])
                depth += body[i][0].count("{") - body[i][0].count("}")
                i += 1
                if depth <= 0 and "{" in "".join(t for t, _ in block):
                    break
            lifted.extend(block)
            continue
        rest.append(body[i])
        i += 1
    return imports, lifted, rest


def generate(snippets, out_dir, swiftsci_path):
    src = os.path.join(out_dir, "Sources", "DocCSnippets")
    os.makedirs(src, exist_ok=True)
    products = ",\n".join(f'                .product(name: "{m}", package: "SwiftSci")' for m in MODULES)
    with open(os.path.join(out_dir, "Package.swift"), "w") as f:
        f.write(f'''// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "DocCSnippets",
    platforms: [.macOS(.v26)],
    dependencies: [.package(path: "{swiftsci_path}")],
    targets: [
        .target(
            name: "DocCSnippets",
            dependencies: [
{products}
            ],
            swiftSettings: [.swiftLanguageMode(.v5)]
        )
    ]
)
''')
    with open(os.path.join(src, "_Fixtures.swift"), "w") as f:
        f.write("""import SwiftDataFrame

/// Stands in for a value supplied at runtime. Snippets are type-checked only and never executed.
func placeholder<T>(_ type: T.Type = T.self) -> T {
    fatalError("DocC snippets are type-checked only")
}

// Conventional supervised-learning names used across SwiftML articles. A snippet that declares its own
// value with the same name shadows these.
let X_train: [[Double]] = [[0.0, 1.0], [1.0, 0.0], [0.2, 0.9], [0.9, 0.1], [0.1, 0.7], [0.8, 0.3]]
let y_train: [Double] = [0, 1, 0, 1, 0, 1]
let X_val: [[Double]] = [[0.3, 0.8], [0.7, 0.2]]
let y_val: [Double] = [0, 1]
let X_test: [[Double]] = [[0.15, 0.85], [0.85, 0.2]]
let y_test: [Double] = [0, 1]

// Conventional DataFrame name used across SwiftDataFrame articles (type-checked only).
let df: DataFrame = placeholder()
""")
    mapping = {}
    for n, snip in enumerate(snippets):
        imports, lifted, body = split_file_scope(snip["lines"])
        header = [f"import {m}" for m in EXTRA_IMPORTS + MODULES] + imports
        lines = header + [f"// {snip['file']}:{snip['line']}"]
        origins = {}
        # Extensions and operators need file scope; type declarations nest in the snippet's namespace so names
        # used by several snippets do not collide.
        file_scope, nested, current = [], [], None
        for text, origin in lifted:
            if not text[:1].isspace() and text.strip():
                current = file_scope if re.match(r"^(?:\w+\s+)*(extension|precedencegroup|infix|prefix|postfix)\b",
                                                 text.strip()) else nested
            (current if current is not None else nested).append((text, origin))
        for text, origin in file_scope:
            lines.append(text)
            origins[len(lines)] = origin
        lines.append(f"enum Snippet_{n} {{")
        for text, origin in nested:
            lines.append("    " + text if text.strip() else text)
            origins[len(lines)] = origin
        lines.append("    @MainActor static func run() async throws {")
        for text, origin in body:
            lines.append("        " + text if text.strip() else text)
            origins[len(lines)] = origin
        lines += ["    }", "}", ""]
        name = f"Snippet_{n:03d}.swift"
        with open(os.path.join(src, name), "w") as f:
            f.write("\n".join(lines))
        mapping[name] = (snip, origins)
    return mapping


def locate(mapping, name, line):
    snip, origins = mapping[name]
    return f"{snip['file']}:{origins.get(line, snip['line'])}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="keep the generated package")
    parser.add_argument("--filter", default="", help="only check articles whose path contains this text")
    parser.add_argument("--work-dir", default="", help="reuse this directory for the generated package")
    args = parser.parse_args()

    snippets = collect(args.filter)
    if not snippets:
        print("No DocC Swift snippets found.")
        return 0
    out_dir = args.work_dir or tempfile.mkdtemp(prefix="docc-snippets-")
    if os.path.isdir(os.path.join(out_dir, "Sources")):
        shutil.rmtree(os.path.join(out_dir, "Sources"))
    mapping = generate(snippets, out_dir, ROOT)
    print(f"Type-checking {len(snippets)} DocC snippets in {out_dir} ...", flush=True)
    proc = subprocess.run(["swift", "build", "--package-path", out_dir,
                           "-Xswiftc", "-continue-building-after-errors"],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    errors = {}
    pattern = re.compile(r"/(Snippet_\d+\.swift):(\d+):\d+:?\s+(?:error:\s+)?(.*)")
    for raw in proc.stdout.splitlines():
        line = re.sub(r"\x1b\[[0-9;]*m", "", raw)
        if "error" not in line:
            continue
        m = pattern.search(line)
        if m:
            where = locate(mapping, m.group(1), int(m.group(2)))
            errors.setdefault(where, []).append(m.group(3))
    if not args.keep and not args.work_dir:
        shutil.rmtree(out_dir, ignore_errors=True)
    if proc.returncode == 0:
        print(f"All {len(snippets)} DocC snippets type-check.")
        return 0
    if not errors:
        print(proc.stdout[-4000:])
        print("Snippet build failed without mappable errors.")
        return 1
    failing = {where.rsplit(":", 1)[0] for where in errors}
    print(f"{len(errors)} error locations in {len(failing)} article(s):")
    for where in sorted(errors, key=lambda w: (w.rsplit(':', 1)[0], int(w.rsplit(':', 1)[1]))):
        for message in dict.fromkeys(errors[where]):
            print(f"  {where}: {message}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
