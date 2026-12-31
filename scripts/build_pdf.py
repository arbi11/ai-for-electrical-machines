"""Build the book PDF with uv run --no-sync scripts/build_pdf.py."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = re.compile(r"#link\(<([A-Za-z0-9:._-]+)>\)\[(?:Figure|Table)~[0-9]+\]")


def prepare_chapter_four(folder):
    """Adapt Markdown in temporary notebook copies for the MyST Typst exporter."""
    for name in ("02_literature_survey.ipynb", "06_mdp_implementation.ipynb"):
        path = folder / name
        if not path.is_file():
            continue
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] != "markdown":
                continue
            text = "".join(cell["source"])
            # MyST drops figures inside a grid. Keep the two original figure
            # blocks, labels and captions, without the web layout directives.
            if "::::{grid}" in text and "fig-level-set-3d" in text:
                text = "\n".join(
                    line for line in text.splitlines()
                    if not line.startswith(("::::{grid}", ":gutter:", ":::{grid-item}"))
                    and line.strip() not in {":::", "::::"}
                )
            # Typst already italicizes letters in math. The exported mathit
            # function is undefined, so use the plain bounds in this equation.
            text = text.replace(r"\mathit{lo}", "lo").replace(r"\mathit{hi}", "hi")
            cell["source"] = text.splitlines(keepends=True)
        path.write_text(json.dumps(notebook, ensure_ascii=False), encoding="utf-8")


def stage_book(stage, project):
    """Copy only the pages, bibliography and assets needed for a saved-output build."""
    for entry in project["toc"]:
        for page in entry.get("children", [entry]):
            path = Path(page["file"])
            (stage / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, stage / path)
    for path in ["myst.yml", *project["bibliography"]]:
        shutil.copyfile(ROOT / path, stage / path)
    shutil.copytree(ROOT / "_static", stage / "_static")
    prepare_chapter_four(stage / "C4_SeqTO")


def prepare_typst(source):
    # The template starts each chapter on a new page. A second break would
    # insert a blank page at chapter boundaries.
    main = source.read_text(encoding="utf-8")
    main = re.sub(r"#pagebreak\(\)\s*(?=^= )", "", main, flags=re.MULTILINE)
    source.write_text(main, encoding="utf-8")

    for chapter in source.parent.glob(f"{source.stem}-*.typ"):
        text = chapter.read_text(encoding="utf-8")
        # Let Typst use the chapter and caption numbers for references.
        corrected = REFERENCE.sub(r"#ref(<\1>)", text)
        if "-c4-seqto." in chapter.name:
            # Keep each plot with its caption, and each short metrics table together.
            corrected = corrected.replace(
                "block(breakable: breakableDefault)\n#figure(\n  image(",
                "block(breakable: false)\n#figure(\n  image(",
            )
            corrected = re.sub(
                r"(?ms)^#tablex\(columns: 2,.*?^\)$",
                r"#block(breakable: false)[\n\g<0>\n]",
                corrected,
            )
        if corrected != text:
            chapter.write_text(corrected, encoding="utf-8")


def main():
    typst = shutil.which("typst")
    if not typst:
        sys.exit("Typst is missing from PATH. Install Typst 0.14.1 and try again.")

    project = yaml.safe_load((ROOT / "myst.yml").read_text(encoding="utf-8"))["project"]
    export = next(e for e in project["exports"] if e["id"] == "book-typst")
    output = Path(export["output"])
    cache = Path("_build/templates/typst")

    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        stage_book(stage, project)
        if (ROOT / cache).is_dir():
            shutil.copytree(ROOT / cache, stage / cache)
        subprocess.run(
            [sys.executable, "-m", "jupyter_book", "build", "--typst"],
            cwd=stage, check=True,
        )
        if (stage / cache).is_dir() and not (ROOT / cache).exists():
            shutil.copytree(stage / cache, ROOT / cache)

        source = stage / output
        prepare_typst(source)
        subprocess.run(
            [typst, "compile", "--root", source.parent, source, source.with_suffix(".pdf")],
            cwd=stage, check=True,
        )
        shutil.copytree(source.parent, (ROOT / output).parent, dirs_exist_ok=True)
    print(f"PDF ready: {output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
