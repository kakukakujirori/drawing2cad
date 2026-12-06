"""Build data/<preset>/ for the benchmarks from their public sources.

    python data/prepare.py [PRESET ...]

Run from the repository root. Each preset reads its sample IDs from
data/<preset>_indices.txt; downloads stay in the Hugging Face cache.
"""

import argparse
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

DATA = Path(__file__).resolve().parent


def write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def eccv(ids: list[str], out: Path) -> None:
    """Dimension the train split's drawings and scale its normalized targets to them."""
    files = [f"train/techdraw/dxf/{i}.dxf" for i in ids]
    files += [f"train/target_step/{i}.step" for i in ids]
    source = Path(
        snapshot_download(
            "jingwei-xu-00/eccv2026-cad-challenge-data",
            repo_type="dataset",
            allow_patterns=files,
        )
    )
    drawings, targets = out / "techdraw_undimensioned", out / "target_step_scaled"
    for i in ids:
        write(
            drawings / f"{i}.dxf", (source / f"train/techdraw/dxf/{i}.dxf").read_bytes()
        )
        write(
            targets / f"{i}.step", (source / f"train/target_step/{i}.step").read_bytes()
        )
    dxfs = [str(drawings / f"{i}.dxf") for i in sorted(ids)]
    run("dim_drawer", *dxfs, "--out", out / "techdraw")
    run(
        "dim_drawer.scale_step",
        "--step-dir",
        targets,
        "--dxf-dir",
        drawings,
        "--out",
        out / "target_step",
    )


def itercad(ids: list[str], out: Path) -> None:
    """Take IterCAD-Draw's drawings and export each CadQuery reference's `r` to STEP."""
    import cadquery as cq

    source = Path(
        snapshot_download(
            "KnowledgeXLab/IterCAD_Data",
            repo_type="dataset",
            allow_patterns=["data/*.tar"],
        )
    )
    benchmark = "benchmark/IterCAD-Draw_1k"
    wanted = {f"{benchmark}/images/{i}.png" for i in ids}
    wanted |= {f"{benchmark}/code/{i}.py" for i in ids}
    found = {}
    for shard in sorted(source.glob("data/*.tar")):
        with tarfile.open(shard) as tar:
            for member in tar:
                if member.name in wanted and (file := tar.extractfile(member)):
                    found[member.name] = file.read()
    (out / "target_step").mkdir(parents=True)
    for i in ids:
        write(out / "techdraw" / f"{i}.png", found[f"{benchmark}/images/{i}.png"])
        scope = {}
        exec(found[f"{benchmark}/code/{i}.py"], scope)  # noqa: S102 - the benchmark's reference
        cq.exporters.export(scope["r"], str(out / "target_step" / f"{i}.step"))


def ortho2cad(ids: list[str], out: Path) -> None:
    """Take the Fusion 360 manual-dimensions drawings and targets from inference.zip."""
    archive = hf_hub_download(
        "AdityaJoglekar/Ortho2CAD_Orthographic_Drawings",
        "inference.zip",
        repo_type="dataset",
    )
    with zipfile.ZipFile(archive) as zf:
        for i in ids:
            write(
                out / "techdraw" / f"{i}.png",
                zf.read(f"inference/test100_images_f360_mdim/{i}.png"),
            )
            write(
                out / "target_step" / f"{i}.step",
                zf.read(f"inference/test100_gt_steps_f360/{i}.step"),
            )


def run(module: str, *args: object) -> None:
    command = [sys.executable, "-m", module, *map(str, args)]
    subprocess.run(command, cwd=DATA.parent, check=True)


BUILDERS = {
    "test_eccv": eccv,
    "test_itercad": itercad,
    "test_ortho2cad_f360_mdim": ortho2cad,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("presets", nargs="*", help=f"default: {' '.join(BUILDERS)}")
    presets = parser.parse_args().presets or list(BUILDERS)
    if unknown := set(presets) - set(BUILDERS):
        parser.error(f"unknown presets: {' '.join(sorted(unknown))}")
    for preset in presets:
        out = DATA / preset
        if out.exists():
            sys.exit(f"{out} exists; remove it to rebuild")
        ids = (DATA / f"{preset}_indices.txt").read_text().split()
        BUILDERS[preset](ids, out)
        print(f"{preset}: {len(ids)} samples in {out}")


if __name__ == "__main__":
    main()
