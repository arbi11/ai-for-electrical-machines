"""Build the book PDF from the repository root with uv run --no-sync scripts/build_pdf.py."""

from pathlib import Path
import re
import shutil
import subprocess
import sys

import yaml


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = re.compile(r"#link\(<([A-Za-z0-9:._-]+)>\)\[(?:Figure|Table)~[0-9]+\]")


def main():
    typst = shutil.which("typst")
    if not typst:
        sys.exit("Typst is missing from PATH. Install Typst 0.14.1 and try again.")

    config = yaml.safe_load((ROOT / "myst.yml").read_text(encoding="utf-8"))
    export = next(e for e in config["project"]["exports"] if e["id"] == "book-typst")
    source = ROOT / export["output"]
    pdf = source.with_suffix(".pdf")

    subprocess.run(
        [sys.executable, "-m", "jupyter_book", "build", "--typst"],
        cwd=ROOT,
        check=True,
    )

    # MyST numbers references by page. Let Typst use the chapter and caption numbers.
    for chapter in source.parent.glob(f"{source.stem}-*.typ"):
        text = chapter.read_text(encoding="utf-8")
        corrected = REFERENCE.sub(r"#ref(<\1>)", text)
        if corrected != text:
            chapter.write_text(corrected, encoding="utf-8")

    subprocess.run(
        [typst, "compile", "--root", source.parent, source, pdf],
        cwd=ROOT,
        check=True,
    )
    print(f"PDF ready: {pdf.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
