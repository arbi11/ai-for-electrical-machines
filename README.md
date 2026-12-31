# Artificial Intelligence for Electrical Machines

### Deep Learning, Reinforcement Learning and Design Optimization

**Arbaaz Khan, PhD**

---

## About the Book

The design and analysis of electrical machines rely heavily on
computationally expensive numerical simulations. As machine geometries
become more complex and design spaces grow, conventional simulation-based
approaches can become increasingly demanding.

This book explores how artificial intelligence can complement
computational electromagnetics in the design, analysis and optimization
of electrical machines.

Through mathematical formulations, numerical simulations and executable
Python notebooks, the book investigates three fundamental questions:

- Can neural networks predict magnetic field distributions directly
  from device geometries?
- Can surrogate models accurately predict electrical machine
  performance across operating conditions?
- Can intelligent agents learn to design electromagnetic devices
  through sequential decision-making?

## Contents

| Chapter | Title | Directory |
|---|---|---|
| 1 | Introduction | `C1_Introduction` |
| 2 | Deep Learning for Magnetic Field Prediction | `C2_MagFieldPred` |
| 3 | Deep Learning for Performance Map Prediction | `C3_PerfMapPred` |
| 4 | Sequence-Based Topology Optimization | `C4_SeqTO` |
| 5 | Deep Reinforcement Learning for Topology Optimization | `C5_DeepRL_SeqTO` |

## Topics Covered

- Computational Electromagnetics
- Finite Element Analysis
- Convolutional Neural Networks
- Uncertainty Quantification
- Recurrent Neural Networks
- Surrogate Modeling
- Transfer Learning
- Topology Optimization
- Markov Decision Processes
- Reinforcement Learning
- Deep Reinforcement Learning

## Computational Framework

The book combines theoretical explanations with computational
experiments using Python, Jupyter notebooks and finite element
simulations.

The accompanying implementations are intended to help readers
understand, reproduce and extend the methods presented throughout
the book.

## Research Background

This book builds upon the author's doctoral research at McGill
University and extends it through additional computational
experiments, implementations and numerical investigations.

**Original doctoral thesis**

Khan, Arbaaz. *Statistical Methods for Design and Analysis of
Electrical Machines*. PhD Thesis, Department of Electrical and
Computer Engineering, McGill University, Montreal, Canada, 2021.

## Publication Status

This book and its accompanying computational resources are currently
under development.

The planned publication includes:

- An online book built with Jupyter Book
- A downloadable PDF edition
- Executable Jupyter notebooks
- Python implementations
- Datasets and pretrained neural networks

## Author

**Arbaaz Khan, PhD**

[GitHub](https://github.com/arbi11)

## Datasets and trained models

Reading the book and building from saved outputs require no downloads.
From the repository root, preview the transfer before running the examples.

```bash
python3 scripts/download.py --query --chapter all
python3 scripts/download.py --query --chapter 2 --list
```

Use `python` if that is the Python command on your system. The preview works
offline. It counts shared files once in the total and skips verified local
files. Transfer size includes compressed archives. Only the listed book
files are installed.

The datasets are private. Your Hugging Face account needs read access
to the datasets used by your chapter.

| Chapter | Hugging Face datasets |
|---|---|
| 2 | `rb1189/compem-book-artifacts`, `rb1189/research_extender-artifacts` |
| 3 | `rb1189/compem-book-artifacts` |
| 4 | `rb1189/ai-for-electrical-machines-data` |
| 5 | `rb1189/compem-book-artifacts`, `rb1189/ai-for-electrical-machines-data` |

Sign in locally with a read token.

```bash
uvx --from huggingface_hub hf auth login
uv run scripts/download.py --chapter 2 --check
uv run scripts/download.py --chapter 2 --download
```

Replace `2` with a chapter number or `all`. The check reads remote metadata
only. The downloader verifies SHA-256 checksums and leaves different local
files untouched. Run the same command again to skip verified files.

Chapter 1 needs no external files. Chapter 2 uses prepared inputs under
`C2_MagFieldPred/dataset/` and weights and training histories under
`C2_MagFieldPred/models/`.

Chapter 3 reads prepared maps, reference data and saved predictions from
`C3_PerfMapPred/dataset/`. The two summary files in `C3_PerfMapPred/metrics/`
are included in the repository. This download supports the notebook examples.
Retraining requires the original training inputs.

Chapter 4 downloads 11 individual files (73,045 bytes in total) into
`C4_SeqTO/dataset/`. The downloader fetches only missing files. The notebooks
use saved genetic algorithm and Q-learning results and do not launch FEMM.

Chapter 5 shares the Chapter 4 C-core GA mask. Its own files still use the
original `runs/` paths.

The downloader supplies external files only. It does not install the
chapter notebooks, run FEMM, or train models.
