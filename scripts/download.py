# /// script
# requires-python = ">=3.12"
# dependencies = ["huggingface_hub>=1,<3", "zstandard>=0.23,<1"]
# ///
"""Query or install the data and pretrained models used by the book.

    python3 scripts/download.py --query --chapter all
    uv run scripts/download.py --check --chapter 2
    uv run scripts/download.py --download --chapter 2

The default is an offline query. Installations use the standard Hugging Face
login and verify both the source downloads and the exact files selected.
"""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]


class Asset(NamedTuple):
    source: str
    path: str
    destination: str
    size: int
    sha256: str

    @property
    def local(self):
        return self.destination or self.path

    @property
    def transfer(self):
        if self.source == "mirror":
            return (*MIRROR, self.path, self.size, self.sha256)
        return (*SNAPSHOT, *ARCHIVES[self.source])


# Frozen inventory from arbi11/compem-book at 32ca2f33f608516ba5b0d4332ee683f6fb2ee695.
# Match artifacts.json to backup/data_manifest.tsv and the sections' run manifests.
# Each archive is fetched once. Only the named members below are installed.
SNAPSHOT = ("rb1189/compem-book-artifacts", "82a05931ab5cf53ee2d646fa32f134968f3fc806")
MIRROR = ("rb1189/research_extender-artifacts", "a32be21c8054de4e149f7d93ca2ec5a17937bbec")
ARCHIVES = {
    "weights1": ("snapshots/2026-12-11/models-part-01.tar.zst", 514_395_083,
                 "78f5c3a3014b922c36d7585b795f5f25c5b18e694aa674f506b91cc42c6758bf"),
    "weights2": ("snapshots/2026-12-11/models-part-02.tar.zst", 186_218_222,
                 "2ac6d4cb3c70e6bad05464e2f6997f6f46bdd2aedc54e6b93c467dceae4ff8f9"),
    "results1": ("snapshots/2026-12-11/pinned-run-artifacts-part-01.tar.zst", 476_939_938,
                 "dd04d0fa52cdf5fb3585579e3393d18660f661ed6dc07a79180543659d08a3d7"),
    "results2": ("snapshots/2026-12-11/pinned-run-artifacts-part-02.tar.zst", 129_901_137,
                 "64c929fc030e9540c7f23f6e6cc24df54d85635b48178260ce407176754c5000"),
    "motor1": ("snapshots/2026-12-11/chapter-2-data-part-05.tar.zst", 237_366_767,
                 "2818c4c704790b60f2bc11a797a0cd54be7da6574463f8d4dc1209413d15e267"),
    "motor2": ("snapshots/2026-12-11/chapter-2-data-part-06.tar.zst", 1_165_473,
                 "2399fc5275b7cee0ebe07575c625c7d012b9e824430e22e8c1d7f6b1cbcde5b5"),
    "maps": ("snapshots/2026-12-28/update-32.tar.zst", 168_101_903,
                 "8c89018a22a6fbc23f70b8e6ad53938c1697d8211859072a1c94418165985ee2"),
}

# Source, original path, installed path, bytes, SHA-256. A blank destination keeps the original path.
CHAPTERS = {
    1: [],
    2: [
        Asset("mirror", "jupyter_book/Chp2/content/dataset/coil_cnn_dataset.pkl",
              "C2_MagFieldPred/dataset/coil_cnn_dataset.pkl", 1_166_725_011,
              "2fbc5d8e32a3804b4629930c9beb2e5b1d3747be26db1186cda4ad2fcbd6df02"),
        Asset("motor1", "C2/dataset/motor_grid_r256/B.npy",
              "C2_MagFieldPred/dataset/motor_grid_r256/B.npy", 262_144_128,
              "ca198af1a399333944129cd290d9b95e4ead1a105e050245f9d4737c755e41a2"),
        Asset("motor1", "C2/dataset/motor_grid_r256/J.npy",
              "C2_MagFieldPred/dataset/motor_grid_r256/J.npy", 262_144_128,
              "0c0f35d09a165869010e61bcd9d05e2881f71e32259f91a5a01eb8fa0832329b"),
        Asset("motor2", "C2/dataset/motor_grid_r256/mask.npy",
              "C2_MagFieldPred/dataset/motor_grid_r256/mask.npy", 65_536_128,
              "8d53319fee6a68cf8795ec81995a6d9849125a2b2b690228e092e41ebe0eaba1"),
        Asset("motor2", "C2/dataset/motor_grid_r256/samples.json",
              "C2_MagFieldPred/dataset/motor_grid_r256/samples.json", 462_982,
              "16f76b97a1545561c91914c1ec670d66324d9c34e0e9659599c0e7d1efc14648"),
        Asset("mirror", "jupyter_book/Chp2/content/dataset/pinn/coil_n100/sample_0000.pkl",
              "C2_MagFieldPred/dataset/pinn/coil_n100/sample_0000.pkl", 4_742_059,
              "b0e529c078297d39c8a0578d20a771e21a48d4ee930976ff34e9e4146ba99c1f"),
        Asset("weights1", "runs/C2/2.4/2026-10-26_073508_baseline/weights/c_core_force_ann.pth",
              "C2_MagFieldPred/models/weights/c_core_force_ann.pth", 21_415,
              "a17ce02a1f7715536869819fd6ccfe31f7a063436a60560d249a13e6bc70370a"),
        Asset("results1", "runs/C2/2.6/2026-10-26_073509_baseline/files/cnn_dense_unet_history.json",
              "C2_MagFieldPred/models/files/cnn_dense_unet_history.json", 4_075,
              "154448c4dcc6d5e1c1297d7ece332d36a50392ca6bfc42cfd17dc16684156593"),
        Asset("results1", "runs/C2/2.6/2026-10-26_073509_baseline/files/cnn_dilated_unet_history.json",
              "C2_MagFieldPred/models/files/cnn_dilated_unet_history.json", 4_102,
              "c994021bb798841f9d05b3a24505d61799b52e8865663fc5b7b625580b6b286a"),
        Asset("results1", "runs/C2/2.6/2026-10-26_073509_baseline/files/coil_baseline_unet_04c_history.json",
              "C2_MagFieldPred/models/files/coil_baseline_unet_04c_history.json", 2_790,
              "d8f1d17df942121ad2c4cf6d1b08e5a86b69a31df9682c4207a480d3a153c144"),
        Asset("mirror", "jupyter_book/_runs/c2_full/kaggle_v2_redl/out/models/coil_baseline_unet_04c.pth",
              "C2_MagFieldPred/models/weights/baseline_unet.pth", 93_274_647,
              "35c4d1cd25bd41b5bf7a7db8e9da7b77ce59002a523f9d202a4f570157bdb61b"),
        Asset("mirror", "jupyter_book/Chp2/content/cnn_dense_unet.pth",
              "C2_MagFieldPred/models/weights/dense_unet.pth", 13_406_693,
              "f9d34f4503902dda86a2e6bb1b33dc0b82bfb91243931dae728ce83e50cee33f"),
        Asset("mirror", "jupyter_book/Chp2/content/cnn_dilated_unet.pth",
              "C2_MagFieldPred/models/weights/dilated_unet.pth", 13_406_781,
              "8a93e78ecca8a773137e2784bd7e5b668d484a045181d52b0bc195aa542dc31a"),
        Asset("results1", "runs/C2/2.7/2026-11-08_081325_rerun/files/mc_dense_unet_history.json",
              "C2_MagFieldPred/models/files/mc_dense_unet_history.json", 1_095,
              "7d64e4059732c0fbf8133a8f85eaf224f5d9189d22cfacd900e8a19ec29e4265"),
        Asset("results1", "runs/C2/2.7/2026-11-08_081325_rerun/files/mc_dilated_unet_history.json",
              "C2_MagFieldPred/models/files/mc_dilated_unet_history.json", 1_121,
              "2b58e5ba3861bf45b2b8441c9879ec207f398ff1c077e3f9f0f20efcaf431398"),
        Asset("weights1", "runs/C2/2.7/2026-11-08_081325_rerun/weights/mc_dense_unet.pth",
              "C2_MagFieldPred/models/weights/mc_dense_unet.pth", 13_406_713,
              "29a5b74800c7f739c8b4b46d85a682067673de456ac198cd8c6d68cb0b82a3b5"),
        Asset("weights1", "runs/C2/2.7/2026-11-08_081325_rerun/weights/mc_dilated_unet.pth",
              "C2_MagFieldPred/models/weights/mc_dilated_unet.pth", 13_406_801,
              "b491978797376812d4b01d5f2a2b035c970384a0ee38d0ec3f7e58b8fda647b9"),
        Asset("results1", "runs/C2/2.7/2026-11-14_014939_motor/files/mc_motor_unet_history.json",
              "C2_MagFieldPred/models/files/mc_motor_unet_history.json", 1_111,
              "868ab525251db8518efcb99a2f5d6e565650c6d94e5ba9ae4667b954965f16d7"),
        Asset("weights1", "runs/C2/2.7/2026-11-14_014939_motor/weights/mc_motor_unet.pth",
              "C2_MagFieldPred/models/weights/mc_motor_unet.pth", 13_409_017,
              "efa2f151f1d4d078b0193738aeddc1f0cf5d6df1cf7d90775fdddbc6af21fc95"),
    ],
    3: [
        Asset("maps", "runs/C3/3.2/2026-12-28_131645_theory/files/phase1_samples.csv",
              "C3_PerfMapPred/dataset/phase1_samples.csv", 2_457,
              "5dbfded31f5a179ebc98f36dda49ae02d491f631c668a782228740256b68b578"),
        Asset("maps", "runs/C3/3.2/2026-12-28_131645_theory/files/phase2_trajectory.csv",
              "C3_PerfMapPred/dataset/phase2_trajectory.csv", 15_734,
              "df2c85bdac1de654aed5830af37ffa23fa6abc5124bfed6f1a357797156795d6"),
        Asset("maps", "runs/C3/3.2/2026-12-28_131645_theory/files/phase3_eta_points.csv",
              "C3_PerfMapPred/dataset/phase3_eta_points.csv", 14_174,
              "46ec79c74916c3f4d072c17f6f68ead475d3a93855cd089eb38e3470c6391949"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/ipm24.fem",
              "C3_PerfMapPred/dataset/ipm24.fem", 23_027,
              "bb6859e1df7438eba314ee887ac5f65b222b62557c667248ee55ab2a76f47518"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/fscw12.fem",
              "C3_PerfMapPred/dataset/fscw12.fem", 17_574,
              "114eac16dc6585f2f65653a2ae1272795eec7932e1a1514776c9279b8774c990"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/torque_vs_position.csv",
              "C3_PerfMapPred/dataset/torque_vs_position.csv", 933,
              "d57e25d58e3da9c1082b246fcd12cb514a196a9eb6ffc02233bee8a1b5e243f7"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/phase3_points.csv",
              "C3_PerfMapPred/dataset/phase3_points.csv", 14_789,
              "b0076f1bbd1542d0db2d38912f6990ab6d95e607608e7ff7c27f4a6602e1b113"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/reference_maps.npz",
              "C3_PerfMapPred/dataset/reference_maps.npz", 188_585,
              "63e9b89336480b1be7ab2d40de9e4e5ead5fef3c0f4eca2c21faaa4065e20f19"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/design_table.csv",
              "C3_PerfMapPred/dataset/design_table.csv", 3_182_743,
              "4b8dca38cde4bcd97ba3a676b9673f5c85604210736157e3f9c9467db78c5d70"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/ipm/designs.npz",
              "C3_PerfMapPred/dataset/ipm/designs.npz", 42_533_331,
              "95303f82595017fa51c882125ea3e1119a3b7c7d9b3e26620945a0b054210675"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/fscw/designs.npz",
              "C3_PerfMapPred/dataset/fscw/designs.npz", 46_777_502,
              "12d77a99593eb2cd97a52129708a07bc14301c93b21f192ac42d4776d7795d92"),
        Asset("maps", "runs/C3/3.3/2026-12-28_131645_data_and_analysis/files/three_ipm_designs.npz",
              "C3_PerfMapPred/dataset/three_ipm_designs.npz", 106_173,
              "5cbe679f9076cdd22f01d4b37fa59b7d7219d9d858de0a7072f05bc82dfb5ebc"),
        Asset("maps", "runs/C3/3.4/2026-12-28_131648_networks/files/hist.npz",
              "C3_PerfMapPred/dataset/hist.npz", 672_568,
              "8022749ece94cd749e011e510847131dadef4c33c2f2ebe02f0b9b5d613065ef"),
        Asset("maps", "runs/C3/3.4/2026-12-28_131648_networks/files/predictions.npz",
              "C3_PerfMapPred/dataset/predictions.npz", 74_802_549,
              "548a2ae7d98e7d622e8c0e1854fa1935b331c8d4b860c22f90329c1d3eabcd0f"),
        Asset("maps", "runs/C3/3.5/2026-12-28_131649_transfer/files/scores.csv",
              "C3_PerfMapPred/dataset/scores.csv", 129_340,
              "2d06441cacd783fb945879e9ea268e1f725c16e8a0a301682c41dc19cc83ea56"),
        Asset("maps", "runs/C3/3.5/2026-12-28_131649_transfer/files/per_design.npz",
              "C3_PerfMapPred/dataset/per_design.npz", 1_944_351,
              "9276380a24dab4a24711b191c1a417259023f09432ae5d32d583638114cbe20b"),
        Asset("maps", "runs/C3/3.6/2026-12-28_131651_results/files/learning_curves.csv",
              "C3_PerfMapPred/dataset/learning_curves.csv", 13_067,
              "3e4f1f6cb992ebb12ddd615939b8bdc6bcb6813d5c57cf7aa1c36645eba76e0b"),
    ],
    4: [
        Asset("results2", "runs/C4/4.6/2026-11-05_090758_ga_coilfix_running/files/ga/ga_best_mask.npy",
              "", 5_168,
              "d789b703a22c31b4f34e0a7caa55f9ddfc50ecb875b1aba74add6a1a95c4fc85"),
        Asset("results2", "runs/C4/4.6/2026-11-05_090758_ga_coilfix_running/files/ga/ga_logbook.json",
              "", 5_065,
              "bccd96d6ec1ad764d47ee422a4b3d076d0330b1f27d989fd1e8bd2da5806c842"),
        Asset("results2", "runs/C4/4.6/2026-11-05_090758_ga_coilfix_running/files/synrm_ga/ga_best_mask.npy",
              "", 328,
              "5df6c8b7c055d72310a212393d76aff28fdfc08345f2017aa1c5ba7301bcb7fc"),
        Asset("results2", "runs/C4/4.6/2026-11-05_090758_ga_coilfix_running/files/synrm_ga/ga_logbook.json",
              "", 3_288,
              "07a5465e898b83d890b24295433c2558f3dd7b1bd0549a2e3c531df7514a438d"),
        Asset("results2", "runs/C4/4.6/2026-11-02_093114_ql_ccore_coilfix/files/training_stats_improved.json",
              "", 10_121,
              "f72ad6b351a5b797d949177d1b4288d6c77eec39d4fe8537b3215bf8835fba5e"),
        Asset("results2", "runs/C4/4.6/2026-11-07_072050_ql_ccore_check_solves/files/replay_and_check.json",
              "", 5_120,
              "c97594c186209f55428d96eaf56a9abc8a720a41b7a17c3f0ca07a4f8624b522"),
        Asset("results2", "runs/C4/4.6/2026-11-07_072050_ql_ccore_check_solves/files/greedy_mask.npy",
              "", 5_168,
              "553f0c3e73371bf8fd5b8ded70fc1c1b75d28afabf79f1a89763dd5783336a03"),
        Asset("results2", "runs/C4/4.6/2026-11-07_072050_ql_ccore_check_solves/files/ep_009_mask.npy",
              "", 5_168,
              "109c727e40edde0065645a4ce48a23a97bf4d85db0185e8fac76b156a766733c"),
        Asset("results2", "runs/C4/4.6/2026-11-07_080428_ql_synrm_5x5_running/files/ql_synrm/training_stats_improved.json",
              "", 3_124,
              "0370a6f058ac4b21df17f7e33b33218bdb03b5de68121e211352ee5efd08ca6d"),
        Asset("results2", "runs/C4/4.6/2026-11-07_080428_ql_synrm_5x5_running/files/ql_synrm/episodes/ep_012_mask.npy",
              "", 328,
              "211f96d4656f40ad421efdb4284b455fa0d6a72717b8cc1a997b3ced5cca5760"),
        Asset("results2", "runs/C4/4.6/2026-11-07_081455_ql_synrm_check_solves/files/scores.json",
              "", 30_167,
              "e522cccbb92fc15fae694418e576da6ea06419fc12c7df59e26b255101b302d2"),
    ],
    5: [
        Asset("results2", "runs/C5/5.4/2026-11-14_014726_dqn_movesA/files/best_mask.npy",
              "", 2_648,
              "5ed1aab2383d64d7aadf2fa58acd65363de37c100f281888b6e922843cc7f920"),
        Asset("results2", "runs/C5/5.4/2026-11-14_014726_dqn_movesA/files/training_stats.json",
              "", 47_260,
              "35450318c4e9b6634913f79de8e46453f508d3e541076cc1142659cef8d25e8c"),
        Asset("weights2", "runs/C5/5.4/2026-11-14_014726_dqn_movesA/weights/checkpoint.pt",
              "", 36_264_352,
              "d201e403667e1c1d4e9320ee99f645283bcce04a8b01b448de3873bc2c078301"),
    ],
}
# The Chapter 5 comparison also reads the Chapter 4 GA design.
CHAPTERS[5].extend(a for a in CHAPTERS[4] if a.path.endswith("/files/ga/ga_best_mask.npy"))


def size(n):
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.2f} {unit}" if unit != "B" else f"{n} B"
        n /= 1000


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def target(asset):
    p = ROOT / asset.local
    if p.is_symlink() or p.resolve() != p or not p.is_relative_to(ROOT):
        raise ValueError(f"Unsafe destination {p}")
    return p


def matches(p, length, sha):
    return p.is_file() and p.stat().st_size == length and digest(p) == sha


def plan(assets):
    """Group missing assets by remote object, even across chapters."""
    pending = {}
    for a in assets:
        p = target(a)
        if p.exists():
            if not matches(p, a.size, a.sha256):
                raise ValueError(f"{a.local} differs from the book copy. Move it aside before retrying.")
        else:
            pending.setdefault(a.transfer, []).append(a)
    return pending


def show(label, assets, pending):
    missing = [a for a in assets if a in pending.get(a.transfer, ())]
    downloads = {a.transfer for a in missing}
    total = sum(a.size for a in assets)
    n = len(missing)
    print(f"{label:<8} {len(assets):>5} {size(total):>12} {n:>9} {len(downloads):>10} "
          f"{size(sum(t[3] for t in downloads)):>12}")


def check_remote(transfers):
    """HEAD only. Check the pinned revision and size before any data transfer."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    failures = []
    for repo, revision, filename, length, sha in transfers:
        url = hf_hub_url(repo, filename, repo_type="dataset", revision=revision)
        try:
            meta = get_hf_file_metadata(url, timeout=30)
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            failures.append(f"{repo}/{filename} ({status or type(exc).__name__})")
            continue
        if (meta.size != length or meta.commit_hash != revision or
                (meta.etag and len(meta.etag) == 64 and meta.etag != sha)):
            failures.append(f"{repo}/{filename} (revision, size or checksum mismatch)")
    if failures:
        raise ValueError("Hugging Face check failed for\n  " + "\n  ".join(failures) +
                         "\nFor 401/403, run 'uvx --from huggingface_hub hf auth login' "
                         "with read access to the listed datasets.")
    print(f"Verified metadata for {len(transfers)} Hugging Face objects.")


def extract(archive, wanted, stage):
    """Stream only allowlisted regular files. Never extract archive paths or links."""
    import zstandard
    remaining = {a.path: a for a in wanted}
    with archive.open("rb") as raw, zstandard.ZstdDecompressor().stream_reader(raw) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                a = remaining.pop(member.name.removeprefix("./"), None)
                if a is None:
                    continue
                if not member.isfile() or member.size != a.size:
                    raise ValueError(f"Invalid archive member {member.name}")
                out = stage / a.local
                out.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as src, out.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                if not matches(out, a.size, a.sha256):
                    raise ValueError(f"Checksum mismatch for {a.path}")
                if not remaining:
                    break
    if remaining:
        raise ValueError("Missing archive members: " + ", ".join(remaining))


def install(pending):
    from huggingface_hub import hf_hub_download
    # Verify one transfer at a time. Reruns skip the groups already installed.
    for i, (transfer, wanted) in enumerate(pending.items(), 1):
        repo, revision, filename, length, sha = transfer
        print(f"[{i}/{len(pending)}] {filename} ({size(length)})", flush=True)
        with TemporaryDirectory(prefix=".book-download-", dir=ROOT) as name:
            stage = Path(name)
            with TemporaryDirectory(dir=stage) as tmp:
                try:
                    src = Path(hf_hub_download(repo, filename, revision=revision,
                                               repo_type="dataset", local_dir=tmp))
                except Exception as exc:
                    raise ValueError(f"Download failed for {filename} ({type(exc).__name__}). "
                                     "Retry to resume from the last verified group.") from None
                if not matches(src, length, sha):
                    raise ValueError(f"Checksum or size mismatch for {filename}")
                if wanted[0].source == "mirror":
                    for a in wanted:
                        out = stage / a.local
                        out.parent.mkdir(parents=True, exist_ok=True)
                        os.link(src, out)
                else:
                    extract(src, wanted, stage)
            for a in wanted:
                dest = target(a)
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.link(stage / a.local, dest)
    print(f"Installed and verified {sum(map(len, pending.values()))} files.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chapter", "-c", default="all", choices=["all", *map(str, CHAPTERS)],
                        type=lambda s: s.lower().removeprefix("c"), help="Chapter number or all (default)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--query", action="store_true", help="Show sizes without connecting (default)")
    mode.add_argument("--check", action="store_true", help="Check pinned remote metadata without downloading")
    mode.add_argument("--download", action="store_true", help="Fetch and verify only missing book files")
    parser.add_argument("--list", action="store_true", help="Include the individual local paths and sizes")
    args = parser.parse_args()
    chapters = list(CHAPTERS) if args.chapter == "all" else [int(args.chapter)]
    assets = list(dict.fromkeys(a for ch in chapters for a in CHAPTERS[ch]))
    if len({a.local for a in assets}) != len(assets):
        raise ValueError("Conflicting entries in the download catalog")
    pending = plan(assets)
    print("Chapter  Files    Installed   Missing    Objects     Transfer")
    for ch in chapters:
        show(f"C{ch}", CHAPTERS[ch], pending)
    if len(chapters) > 1:
        show("Unique", assets, pending)
    print(f"{len(assets)} files, {sum(a.size for a in assets):,} bytes after installation. "
          f"{len(pending)} remote objects, {sum(t[3] for t in pending):,} bytes to fetch.")
    if args.list:
        for a in assets:
            state = "missing" if a in pending.get(a.transfer, ()) else "verified"
            print(f"  {state:8} {a.size:>14,}  {a.local}")
    if args.check and assets:
        check_remote(dict.fromkeys(a.transfer for a in assets))
    elif args.download:
        if not pending:
            print("No downloads needed.")
            return
        check_remote(pending)
        install(pending)


if __name__ == "__main__":
    try:
        main()
    except ImportError as exc:
        raise SystemExit(f"{exc}. Use 'uv run scripts/download.py' for network commands.") from None
    except (ValueError, OSError, tarfile.TarError) as exc:
        raise SystemExit(str(exc)) from None
