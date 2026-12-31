"""Write-once, timestamped run folders for every weight, metric and figure in the book.

Every run of a notebook section gets its own folder; nothing is ever overwritten, so the
history of each number is kept. The book reads only the run that is pinned for a section.

Layout (all times UTC)::

    runs/<chapter>/<section>/<YYYY-MM-DD_HHMMSS>_<tag>/
        manifest.json    run id, start/finish time, seed, config, environment, inputs
                         (path, size, SHA-256), code (notebook and modules, SHA-256),
                         files (path, size, SHA-256)
        metrics.json     every number the text quotes from this run
        weights/<name>.pth
        figures/<name>.png
        files/<name>     other artefacts (histories, tables, seeds)
        log.txt
    runs/<chapter>/<section>/current.json   the pinned run (written only by pin())
    runs/<chapter>/<section>/pins.jsonl     every pin, in order

Writing::

    import compem_runs as cr
    run = cr.start("2.6", "evaluation", config={"batch_size": 6}, seed=42,
                   notebook="04c_cnn_training.ipynb")
    run.input("dataset/coil_cnn_dataset.pkl")      # path, size and SHA-256; never copied
    run.save_weights(model, "dilated_unet")
    run.metrics({"test_nmse_pct": 0.175})
    run.figure(fig, "val_nmse")
    run.log("trained 50 epochs")
    run.finish()                                   # writes manifest.json, freezes the folder

Reading::

    cur = cr.use("2.6")              # the pinned run
    torch.load(cur.weights("dilated_unet"))
    run.input(cur.weights("dilated_unet"), "weights:dilated_unet")   # reuse without copying
    cur.metric("test_nmse_pct")
    cr.pin("2.6", "2026-10-26_081500_evaluation", note="...")   # the only way to change it
"""

import datetime as _dt
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
_C2 = ROOT / "C2_MagFieldPred"
_C2_MODELS = _C2 / "models"
_HASH_CACHE = RUNS / ".sha256_cache.json"


# ----------------------------------------------------------------------------- helpers
def _now():
    return _dt.datetime.now(_dt.timezone.utc)


def _chapter_of(section):
    head = str(section).split(".")[0]
    return f"C{head}" if head.isdigit() else head


def _section_dir(section, chapter=None, root=None):
    return Path(root or RUNS) / (chapter or _chapter_of(section)) / str(section)


def _rel(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def sha256(path, block=1 << 24):
    """SHA-256 of a file. Large files are cached by (path, size, mtime) in
    runs/.sha256_cache.json, so a 1 GB dataset is read once, not on every run."""
    path = Path(path).resolve()
    st = path.stat()
    key = f"{path}|{st.st_size}|{st.st_mtime_ns}"
    cache = {}
    if st.st_size > 64 << 20 and _HASH_CACHE.exists():
        try:
            cache = json.loads(_HASH_CACHE.read_text())
        except ValueError:
            cache = {}
        if key in cache:
            return cache[key]
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    digest = h.hexdigest()
    if st.st_size > 64 << 20:
        cache[key] = digest
        _HASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        _HASH_CACHE.write_text(json.dumps(cache, indent=1))
    return digest


def notebook_code_sha256(path):
    """SHA-256 of a notebook's code cells only, so the hash does not change with its outputs."""
    nb = json.loads(Path(path).read_text(encoding="utf-8"))
    code = "\n\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    return hashlib.sha256(code.encode("utf-8")).hexdigest()


def _environment():
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "machine": platform.node()}
    for mod in ("torch", "numpy", "scipy", "sklearn", "pandas", "matplotlib"):
        m = sys.modules.get(mod)
        if m is not None:
            env[mod] = getattr(m, "__version__", "?")
    torch = sys.modules.get("torch")
    if torch is not None:
        env["cuda_available"] = bool(torch.cuda.is_available())
        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
        env["torch_threads"] = torch.get_num_threads()
    return env


def _book_modules():
    """Book modules imported by this process (files under the book root, outside .venv)."""
    mods = {}
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None)
        if not f or ".venv" in f or not f.endswith(".py"):
            continue
        p = Path(f) if os.path.isabs(f) else Path.cwd() / f
        p = p.resolve()
        if ROOT in p.parents and p.is_file():
            mods[_rel(p)] = sha256(p)
    return dict(sorted(mods.items()))


def _jsonable(x):
    if hasattr(x, "item") and callable(x.item):
        try:
            return x.item()
        except (ValueError, RuntimeError):
            pass
    if hasattr(x, "tolist"):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    raise TypeError(f"not JSON serialisable: {type(x).__name__}")


def _freeze(path):
    path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


# ----------------------------------------------------------------------------- writing
class Run:
    """One write-once run folder. Create it with start()."""

    def __init__(self, section, tag, config, seed, notebook, chapter, root):
        self.section, self.tag, self.seed = str(section), tag, seed
        self.config = dict(config or {})
        self.started = _now()
        self.run_id = f"{self.started:%Y-%m-%d_%H%M%S}_{tag}"
        self.path = _section_dir(section, chapter, root) / self.run_id
        self.path.mkdir(parents=True, exist_ok=False)       # refuses an existing run
        self._inputs, self._metrics, self._notes = [], {}, {}
        self._notebook = None
        if notebook:
            nb = Path(notebook).resolve()
            self._notebook = {"path": _rel(nb), "code_sha256": notebook_code_sha256(nb)}
        self._done = False
        self.log(f"run {self.run_id} started")

    def _target(self, sub, name):
        if self._done:
            raise RuntimeError(f"run {self.run_id} is finished; start a new run")
        p = self.path / sub / name
        if p.exists():
            raise FileExistsError(f"{p} exists; runs are write-once")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def input(self, path, role=None):
        """Record an input by path, size and SHA-256 (the file is not copied)."""
        p = Path(path).resolve()
        # The notebooks read the prepared grids. FEMM's raw solutions are only
        # provenance there, so readers need not download them too.
        if not p.exists() and p in (_C2 / "dataset/motor24_fields", _C2 / "dataset/transformer_fields"):
            self.log(f"Using the prepared grid without the raw solutions of {p.name}.")
            return None
        if p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.is_file())
            digest = hashlib.sha256("".join(f"{f.relative_to(p)}:{sha256(f)}\n"
                                            for f in files).encode()).hexdigest()
            entry = {"path": _rel(p), "files": len(files),
                     "size": sum(f.stat().st_size for f in files), "sha256_tree": digest}
        else:
            entry = {"path": _rel(p), "size": p.stat().st_size, "sha256": sha256(p)}
            if _mirrors():
                entry["mirrors"] = mirror_copies(p, entry["sha256"])
        if role:
            entry["role"] = role
        self._inputs.append(entry)
        return entry

    def save_weights(self, model, name):
        """Save a model's state_dict (or a state_dict) as weights/<name>.pth; returns the path."""
        import torch
        state = model.state_dict() if hasattr(model, "state_dict") else model
        p = self._target("weights", f"{name}.pth")
        torch.save(state, p)
        return p

    def add_file(self, src, name=None, sub="files"):
        """Copy an existing artefact (weights, history, table) into the run; returns the path."""
        src = Path(src)
        p = self._target(sub, name or src.name)
        shutil.copy2(src, p)
        return p

    def save_json(self, obj, name):
        """Write obj as files/<name>.json; returns the path."""
        p = self._target("files", f"{name}.json")
        p.write_text(json.dumps(obj, indent=1, default=_jsonable))
        return p

    def metrics(self, values):
        """Add numbers to metrics.json. A key cannot be set twice to different values."""
        for k, v in values.items():
            v = json.loads(json.dumps(v, default=_jsonable))
            if k in self._metrics and self._metrics[k] != v:
                raise ValueError(f"metric {k!r} already recorded as {self._metrics[k]!r}")
            self._metrics[k] = v
        return self._metrics

    def figure(self, fig, name, dpi=200):
        """Save a matplotlib figure as figures/<name>.png; returns the path."""
        p = self._target("figures", f"{name}.png")
        fig.savefig(p, dpi=dpi, bbox_inches="tight")
        return p

    def note(self, key, value):
        """Free-form provenance recorded in the manifest (e.g. where a number came from)."""
        self._notes[key] = value

    def log(self, message):
        with open(self.path / "log.txt", "a", encoding="utf-8") as f:
            f.write(f"{_now():%Y-%m-%dT%H:%M:%SZ} {message}\n")

    def finish(self):
        """Write metrics.json and manifest.json, make every file read-only."""
        if self._done:
            return self.path
        finished = _now()
        self.log(f"run {self.run_id} finished")
        (self.path / "metrics.json").write_text(
            json.dumps(self._metrics, indent=1, default=_jsonable))
        files = []
        for f in sorted(self.path.rglob("*")):
            if f.is_file() and f.name != "manifest.json":
                files.append({"path": str(f.relative_to(self.path)),
                              "size": f.stat().st_size, "sha256": sha256(f)})
        manifest = {
            "run_id": self.run_id, "chapter": self.path.parent.parent.name,
            "section": self.section, "tag": self.tag,
            "started_utc": self.started.isoformat(timespec="seconds"),
            "finished_utc": finished.isoformat(timespec="seconds"),
            "seed": self.seed, "config": self.config, "environment": _environment(),
            "notebook": self._notebook, "modules": _book_modules(),
            "inputs": self._inputs, "notes": self._notes, "files": files,
        }
        (self.path / "manifest.json").write_text(
            json.dumps(manifest, indent=1, default=_jsonable))
        for f in self.path.rglob("*"):
            if f.is_file():
                _freeze(f)
        self._done = True
        return self.path


def start(section, tag, config=None, seed=None, notebook=None, chapter=None, root=None):
    """Create runs/<chapter>/<section>/<UTC timestamp>_<tag>/ and return its Run."""
    return Run(section, tag, config, seed, notebook, chapter, root)


# ----------------------------------------------------------------------------- reading
class Pinned:
    """Read-only view of a finished run."""

    def __init__(self, path):
        self.path = Path(path)
        # The published training runs share the reader's models directory.
        # Keep any existing historical run in preference to the release copy.
        if self.path == _C2_MODELS or (not self.path.exists() and self.path in (
            RUNS / "C2/2.7/2026-11-08_081325_rerun",
            RUNS / "C2/2.6/2026-12-30_141859_motor",
            RUNS / "C2/2.6/2026-12-30_150405_transformer",
        )):
            if not _C2_MODELS.is_dir():
                raise FileNotFoundError("From the book root run: uv run scripts/download.py --chapter 2 --download")
            # Start and end of a training, for the notebooks that quote its duration.
            times = _C2 / "metrics" / f"{self.path.name}.json"
            self.path = _C2_MODELS
            self.run_id = "C2 published models"
            self.manifest, self.metrics = {}, {}
            if times.is_file():
                self.manifest = json.loads(times.read_text(encoding="utf-8"))
            return
        self.run_id = self.path.name
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.metrics = json.loads((self.path / "metrics.json").read_text())

    def weights(self, name):
        """Path of weights/<name>.pth, or of the weights this run loaded from another run
        (an input recorded with role "weights:<name>"), after checking its SHA-256."""
        p = self.path / "weights" / f"{name}.pth"
        if p.exists():
            return p
        for entry in self.manifest.get("inputs", []):
            if entry.get("role") == f"weights:{name}":
                ref = ROOT / entry["path"]
                if sha256(ref) != entry["sha256"]:
                    raise ValueError(f"{ref} changed since run {self.run_id} used it")
                return ref
        raise FileNotFoundError(f"run {self.run_id} has no weights {name!r}")

    def file(self, name):
        """Path of files/<name>, or of a file this run used from another run (an input
        recorded with role "file:<name>"), after checking its SHA-256."""
        p = self.path / "files" / name
        if p.exists():
            return p
        for entry in self.manifest.get("inputs", []):
            if entry.get("role") == f"file:{name}":
                ref = ROOT / entry["path"]
                if sha256(ref) != entry["sha256"]:
                    raise ValueError(f"{ref} changed since run {self.run_id} used it")
                return ref
        raise FileNotFoundError(f"run {self.run_id} has no file {name!r}")

    def metric(self, key):
        if key not in self.metrics:
            raise KeyError(f"run {self.run_id} has no metric {key!r}")
        return self.metrics[key]


class _Chapter3Inputs(Pinned):
    """Read Chapter 3 data and published metrics without a research run directory."""

    def __init__(self, section):
        self.section = section
        self.path = ROOT / "C3_PerfMapPred"
        self.run_id = f"Chapter 3 published inputs ({section})"
        self.manifest, self.metrics = {}, {}
        metrics = {"3.3": "data_and_analysis.json", "3.4": "networks.json"}.get(section)
        if metrics:
            self.metrics = json.loads((self.path / "metrics" / metrics).read_text(encoding="utf-8"))

    def file(self, name):
        # Use the same filenames, sizes and checksums as the downloader.
        from scripts.download import CHAPTERS, matches, target

        # The results use the same IPM designs as the data analysis.
        if self.section == "3.6" and name == "designs.npz":
            name = "ipm/designs.npz"
        local = f"C3_PerfMapPred/dataset/{name}"
        asset = next((a for a in CHAPTERS[3] if a.local == local), None)
        if asset is None:
            raise FileNotFoundError(f"Unknown Chapter 3 input: {name}")
        path = target(asset)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {local}. From the book root run: uv run scripts/download.py --chapter 3 --download"
            )
        if not matches(path, asset.size, asset.sha256):
            raise ValueError(f"{local} differs from the verified Chapter 3 data.")
        return path


class _Chapter4Inputs(Pinned):
    """Read Chapter 4's stored results and published metrics without a research run directory.

    Sections 4.6 and 4.7 are the runs that notebooks 05 and 06 pin (cr.use("4.6"), cr.use("4.7")); their files are
    the stored results that scripts/download.py --chapter 4 installs under C4_SeqTO/dataset/.
    """

    def __init__(self, section):
        self.section = section
        self.path = ROOT / "C4_SeqTO"
        self.run_id = f"Chapter 4 published inputs ({section})"
        self.manifest, self.metrics = {}, {}
        metrics = self.path / "metrics" / {"4.6": "c45_synrm_femm.json", "4.7": "c46_synrm_femm.json"}[section]
        if metrics.is_file():
            self.metrics = json.loads(metrics.read_text(encoding="utf-8"))

    def file(self, name):
        # Use the same filenames, sizes and checksums as the downloader.
        from scripts.download import CHAPTERS, matches, target

        local = f"C4_SeqTO/dataset/{name}"
        asset = next((a for a in CHAPTERS[4] if a.local == local), None)
        if asset is None:
            raise FileNotFoundError(f"Unknown Chapter 4 input: {name}")
        path = target(asset)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {local}. From the book root run: uv run scripts/download.py --chapter 4 --download"
            )
        if not matches(path, asset.size, asset.sha256):
            raise ValueError(f"{local} differs from the verified Chapter 4 results.")
        return path


def use(section, chapter=None, root=None):
    """The run pinned for a section (runs/<chapter>/<section>/current.json)."""
    d = _section_dir(section, chapter, root)
    cur = d / "current.json"
    if not cur.exists():
        if d in (RUNS / "C2/2.4", RUNS / "C2/2.6"):
            return Pinned(_C2_MODELS)
        if d.parent == RUNS / "C3" and d.name in {"3.2", "3.3", "3.4", "3.5", "3.6"}:
            return _Chapter3Inputs(d.name)
        if d.parent == RUNS / "C4" and d.name in {"4.6", "4.7"}:
            return _Chapter4Inputs(d.name)
        raise FileNotFoundError(f"no run pinned for section {section} ({cur})")
    return Pinned(d / json.loads(cur.read_text())["run_id"])


def pin(section, run_id, note="", chapter=None, root=None):
    """Make run_id the run the book uses for a section. Only finished runs can be pinned."""
    d = _section_dir(section, chapter, root)
    run = d / run_id
    if not (run / "manifest.json").exists():
        raise FileNotFoundError(f"{run} is not a finished run")
    entry = {"run_id": run_id, "pinned_utc": _now().isoformat(timespec="seconds"), "note": note}
    with open(d / "pins.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    cur = d / "current.json"
    if cur.exists():
        cur.chmod(cur.stat().st_mode | stat.S_IWUSR)
    cur.write_text(json.dumps(entry, indent=1))
    return entry


def history(section, chapter=None, root=None):
    """All runs of a section, oldest first."""
    d = _section_dir(section, chapter, root)
    return sorted(p.name for p in d.iterdir() if (p / "manifest.json").exists()) if d.exists() else []


# ----------------------------------------------------------------------------- external mirrors
# A mirror index (runs/mirrors/<name>.json) lists the files of an external copy of the book's
# artefacts, e.g. the Hugging Face backup, with their SHA-256 (large files) or git blob SHA-1
# (small files). Run.input() then records, for every input, the mirror paths that hold a
# byte-identical copy ("mirrors": [] means no mirror has it). See runs/README.md.
_MIRRORS = None


def _git_blob_sha1(path):
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _mirrors():
    global _MIRRORS
    if _MIRRORS is None:
        _MIRRORS = []
        for f in sorted((RUNS / "mirrors").glob("*.json")):
            m = json.loads(f.read_text())
            m["_by_sha256"], m["_by_size"] = {}, {}
            for e in m["files"]:
                if e.get("sha256"):
                    m["_by_sha256"].setdefault(e["sha256"], []).append(e)
                else:
                    m["_by_size"].setdefault(e.get("size"), []).append(e)
            _MIRRORS.append(m)
    return _MIRRORS


def mirror_path(m, book_path):
    """The path a book file would have in mirror m."""
    for book_prefix, repo_prefix in m.get("path_map", {}).items():
        if book_path.startswith(book_prefix):
            return m.get("prefix", "") + repo_prefix + book_path[len(book_prefix):]
    return m.get("prefix", "") + book_path


def mirror_copies(path, digest=None):
    """Mirror entries holding a byte-identical copy of a local file."""
    path = Path(path)
    digest = digest or sha256(path)
    out, blob = [], None
    for m in _mirrors():
        hits = list(m["_by_sha256"].get(digest, []))
        same_size = m["_by_size"].get(path.stat().st_size, [])
        if same_size:
            blob = blob or _git_blob_sha1(path)
            hits += [e for e in same_size if e.get("git_blob_sha1") == blob]
        for e in hits:
            out.append({"mirror": m["name"], "repo": m["repo"], "revision": m["revision"], "path": e["path"]})
    return out


def mirror_status(path, digest=None):
    """'identical' (a mirror holds the same bytes), 'different' (the mirror has a file at the
    corresponding path with other bytes) or 'none', with the mirror paths."""
    copies = mirror_copies(path, digest)
    if copies:
        return "identical", [c["path"] for c in copies]
    rel = _rel(path)
    for m in _mirrors():
        p = mirror_path(m, rel)
        if any(e["path"] == p for e in m["files"]):
            return "different", [p]
    return "none", []


# ----------------------------------------------------------------------------- command line
def _chapter_runs(chapter):
    base = RUNS / chapter
    for sec in sorted((d for d in base.iterdir() if d.is_dir()),
                      key=lambda d: [int(x) if x.isdigit() else x for x in d.name.split(".")]):
        yield sec


def _cmd_status(a):
    for sec in _chapter_runs(a.chapter):
        runs = history(sec.name, a.chapter)
        cur = sec / "current.json"
        pinned = json.loads(cur.read_text())["run_id"] if cur.exists() else "-"
        n = len(json.loads((sec / pinned / "metrics.json").read_text())) if pinned != "-" else 0
        print(f"{sec.name:6s} {len(runs):3d} runs  pinned {pinned:40s} {n:4d} metrics")


def _cmd_verify(a):
    """Re-hash every file of every run and every input of the pinned runs."""
    problems = 0
    for sec in _chapter_runs(a.chapter):
        cur = sec / "current.json"
        pinned = json.loads(cur.read_text())["run_id"] if cur.exists() else None
        for run in history(sec.name, a.chapter):
            man = json.loads((sec / run / "manifest.json").read_text())
            for f in man["files"]:
                p = sec / run / f["path"]
                if not p.exists() or sha256(p) != f["sha256"]:
                    problems += 1
                    print(f"CHANGED  {sec.name} {run}: {f['path']}")
            if run != pinned:
                continue
            for e in man["inputs"]:
                p = ROOT / e["path"]
                if not p.exists():
                    problems += 1
                    print(f"MISSING  {sec.name} {run}: input {e['path']}")
                elif "sha256" in e and sha256(p) != e["sha256"]:
                    problems += 1
                    print(f"CHANGED  {sec.name} {run}: input {e['path']}")
    print(f"{problems} problems")
    return min(problems, 255)


def _cmd_pin(a):
    print(pin(a.section, a.run_id, a.note, a.chapter))


def _cmd_history(a):
    print("\n".join(history(a.section, a.chapter)))


def _output_text(nb_path, cell):
    """Text of the stored outputs of one notebook cell (index, or '#| label:' of the cell)."""
    nb = json.loads((ROOT / nb_path).read_text(encoding="utf-8"))
    cells = nb["cells"]
    if isinstance(cell, int):
        c = cells[cell]
    else:
        c = next(c for c in cells if "".join(c["source"]).startswith(f"#| label: {cell}"))
    parts = []
    for o in c.get("outputs", []):
        if "text" in o:
            parts.append("".join(o["text"]))
        for kind in ("text/plain", "text/html"):
            if kind in o.get("data", {}):
                parts.append("".join(o["data"][kind]))
    return "\n".join(parts)


def _number(s):
    s = str(s).replace(",", "").replace("−", "-").strip().rstrip("%")
    v = float(s)
    return int(v) if v.is_integer() and "." not in s and "e" not in s.lower() else v


def _dotted(obj, key):
    for k in key.split("."):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


def backfill_section(chapter, section, spec, dry=False):
    """Register the existing artefacts of one section as a run, from a backfill spec.
    Nothing is recomputed: files are recorded by hash, numbers are read from stored records."""
    metrics, notes, used = {}, {}, []
    for m in spec.get("metrics", []):
        if "json" in m:
            data = json.loads((ROOT / m["json"]).read_text())
            keys = m.get("keys") or {k: k for k, v in data.items() if isinstance(v, (int, float))}
            for name, path in keys.items():
                metrics[name] = _dotted(data, path)
                notes[name] = f"{m['json']}: {path}"
            used.append(m["json"])
        elif "regex" in m:
            src = m.get("notebook") or m["text"]
            text = _output_text(src, m["cell"]) if "notebook" in m else (ROOT / src).read_text(errors="replace")
            hit = re.search(m["regex"], text, re.S)
            if not hit:
                raise ValueError(f"{section}: {m['regex']!r} not found in {src}")
            names = m["key"] if isinstance(m["key"], list) else [m["key"]]
            for i, name in enumerate(names, 1):
                metrics[name] = _number(hit.group(i))
                notes[name] = f"{src}" + (f" cell {m['cell']}" if "cell" in m else "") + f": {m['regex']}"
            used.append(src)
        else:
            metrics[m["key"]] = m["value"]
            notes[m["key"]] = m["source"]
    if dry:
        print(json.dumps({"section": section, "metrics": metrics, "notes": notes}, indent=1, default=str))
        return None
    run = start(section, spec.get("tag", "baseline"), config=spec.get("config"), seed=spec.get("seed"),
                notebook=(ROOT / spec["notebook"]) if spec.get("notebook") else None, chapter=chapter)
    for e in spec.get("inputs", []):
        run.input(ROOT / e["path"], e.get("role"))
    for e in spec.get("weights", []):
        run.input(ROOT / e["path"], f"weights:{e['name']}")
    for e in spec.get("files", []):
        run.input(ROOT / e["path"], f"file:{e['name']}")
    for src in dict.fromkeys(used):
        if not any(i["path"] == _rel(ROOT / src) for i in run._inputs):
            run.input(ROOT / src, "metric source")
    run.metrics(metrics)
    for k, v in {**notes, **spec.get("notes", {})}.items():
        run.note(k, v)
    run.log(spec.get("log", "backfill: existing artefacts registered by hash, nothing recomputed"))
    return run.finish()


def _cmd_backfill(a):
    import yaml
    spec_path = RUNS / a.chapter / "backfill.yaml"
    spec = yaml.safe_load(spec_path.read_text())
    for section, s in spec["sections"].items():
        if a.section and str(section) != a.section:
            continue
        path = backfill_section(a.chapter, str(section), s, a.dry_run)
        if path:
            print(f"{section}: {_rel(path)}")
            if a.pin:
                pin(str(section), path.name, s.get("pin_note", "backfill"), a.chapter)


def _cmd_mirror_index(a):
    """Write runs/mirrors/<name>.json from a Hugging Face repo (or a saved listing)."""
    if a.listing:
        lst = json.loads(Path(a.listing).read_text())
        files, revision = lst["files"], lst["revision"]
    else:
        from huggingface_hub import HfApi
        info = HfApi().repo_info(a.repo, repo_type=a.repo_type, files_metadata=True)
        revision = info.sha
        files = [{"path": s.rfilename, "size": s.size, "sha256": s.lfs.sha256 if s.lfs else None,
                  "blob_id": s.blob_id} for s in info.siblings]
    index = {"name": a.name, "kind": "huggingface", "repo": a.repo, "repo_type": a.repo_type,
             "revision": revision, "prefix": a.prefix,
             "path_map": dict(x.split("=", 1) for x in a.map),
             "listed_utc": _now().isoformat(timespec="seconds"),
             "files": [{"path": f["path"], "size": f["size"], "sha256": f.get("sha256"),
                        "git_blob_sha1": f.get("git_blob_sha1") or f.get("blob_id")} for f in files]}
    out = RUNS / "mirrors" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(index, indent=0))
    print(f"{out}: {len(files)} files at revision {revision}")


def _cmd_mirror_status(a):
    """For every input and file of the chapter's pinned runs: is there an identical copy on a mirror?"""
    rows = []
    for sec in _chapter_runs(a.chapter):
        cur = sec / "current.json"
        if not cur.exists():
            continue
        run = json.loads(cur.read_text())["run_id"]
        man = json.loads((sec / run / "manifest.json").read_text())
        items = [(ROOT / e["path"], e.get("role") or "input", e.get("sha256")) for e in man["inputs"] if "sha256" in e]
        items += [(sec / run / f["path"], "run file", f["sha256"]) for f in man["files"]]
        for p, role, digest in items:
            status, where = mirror_status(p, digest) if p.exists() else ("missing locally", [])
            rows.append({"section": sec.name, "run_id": run, "path": _rel(p), "role": role,
                         "sha256": digest, "mirror": status, "mirror_paths": where})
    out = RUNS / a.chapter / "mirror_status.json"
    out.write_text(json.dumps({"checked_utc": _now().isoformat(timespec="seconds"),
                               "mirrors": [{k: m[k] for k in ("name", "repo", "revision")} for m in _mirrors()],
                               "artefacts": rows}, indent=1))
    from collections import Counter
    for sec in dict.fromkeys(r["section"] for r in rows):
        c = Counter(r["mirror"] for r in rows if r["section"] == sec)
        print(f"{sec:6s} " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
    print(f"written {_rel(out)}")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m compem_runs", description="Audit tooling for runs/.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("status", help="pinned run of every section of a chapter")
    p.add_argument("chapter")
    p.set_defaults(fn=_cmd_status)
    p = sub.add_parser("verify", help="re-hash all run files and the inputs of the pinned runs")
    p.add_argument("chapter")
    p.set_defaults(fn=_cmd_verify)
    p = sub.add_parser("pin", help="make a finished run the one the book uses")
    p.add_argument("section"); p.add_argument("run_id"); p.add_argument("--note", default="")
    p.add_argument("--chapter")
    p.set_defaults(fn=_cmd_pin)
    p = sub.add_parser("history", help="all runs of a section, oldest first")
    p.add_argument("section"); p.add_argument("--chapter")
    p.set_defaults(fn=_cmd_history)
    p = sub.add_parser("backfill", help="register existing artefacts from runs/<chapter>/backfill.yaml")
    p.add_argument("chapter"); p.add_argument("--section"); p.add_argument("--pin", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=_cmd_backfill)
    p = sub.add_parser("mirror-index", help="index an external copy (Hugging Face repo) by hash")
    p.add_argument("repo"); p.add_argument("--repo-type", default="dataset")
    p.add_argument("--name", default="hf"); p.add_argument("--prefix", default="")
    p.add_argument("--map", nargs="*", default=[], help="BOOKPREFIX=REPOPREFIX, e.g. C2/=Chp2/content/")
    p.add_argument("--listing", help="saved listing JSON instead of querying the Hub")
    p.set_defaults(fn=_cmd_mirror_index)
    p = sub.add_parser("mirror-status", help="mirror status of every artefact of a chapter's pinned runs")
    p.add_argument("chapter")
    p.set_defaults(fn=_cmd_mirror_status)
    a = ap.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
