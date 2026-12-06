# From Emergent Trajectories to Actionable Harnesses: Zero-Shot Drawing-to-CAD Reconstruction with Local VLMs

<!-- TODO(release): authors, paper link and BibTeX once the paper is public. -->

Reconstructing editable 3D CAD models from 2D engineering drawings is crucial for industrial design automation, yet challenging as it requires interpreting multi-view correspondences and dimension annotations.
While frontier vision-language models (VLMs) excel at this task in zero-shot settings, their industrial adoption is hindered by proprietary data privacy concerns.
Thus, we investigate transferring this capability to locally deployable models zero-shot.
Since frontier VLMs solve this task via general reasoning, we hypothesize that their reasoning trajectories can be explicitly formalized into an inference harness to guide local models.
Systematically analyzing their reasoning and tool-use trajectories, we find that all examined models spontaneously follow an interpretation--modeling--verification pipeline, while high-performing models exhibit markedly deeper reasoning by externalizing numerical calculations and performing feature-specific geometric scrutiny.
Based on these findings, we propose a multi-stage inference harness providing local VLMs with two complementary forms of support: (1) workflow-level structuring via a coder-auditor architecture that enforces structured drawing interpretation prior to CAD programming, and (2) geometric reasoning scaffolding via deterministic tools, including subpixel curve fitting and projection-aligned discrepancy localization.
Extensive evaluations across three benchmarks show that our training-free harness substantially improves reconstruction fidelity for open-weight VLMs, demonstrating that formalizing frontier models' structured workflows and grounded geometric scrutiny effectively unlocks local VLMs for practical CAD automation.

## Contents

| Directory | What it holds |
| --- | --- |
| [`zeroshot/`](zeroshot/README.md) | The coder-auditor harness, the Native baselines, and scoring |
| [`dim_drawer/`](dim_drawer/README.md) | Adds dimensions to the ECCV drawings and scales their STEP files to match |
| `tests/` | Unit and integration tests (`python -m pytest tests`) |

## Environments

Run the setup from this directory on Linux with Conda. Sandboxed CAD execution
requires Bubblewrap (`bwrap`) and working user namespaces.

```bash
conda create -y -n drawing2cad -c conda-forge python=3.12 pip cadquery ocp=7.9.3.1 pythonocc-core pyvista
conda activate drawing2cad
python -m pip install -r requirements.txt
```

Prepare the [data](#data), then follow the [run guide](zeroshot/README.md) to
choose a model, run the harness or a baseline, and score the results.

## Data

Each benchmark has 50 drawing–CAD pairs under `data/<input preset>/`, which the
[input presets](zeroshot/configs/input/) read; `data/<input preset>_indices.txt`
lists their sample IDs. Pairs whose drawing and
reference CAD disagree were removed, and every reference is a single solid.
The ECCV pairs were sampled uniformly at random; for IterCAD-Bench and the
Ortho2CAD Fusion 360 manual-dimensions set, more complex parts were preferred
so that their complexity comes closer to the ECCV subset. Each dataset keeps its
own license: the ECCV data carries per-model Thingiverse Creative Commons
licenses, IterCAD is Apache-2.0, and Ortho2CAD derives from the
[Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset),
which is limited to non-commercial research.

The commands below run from this directory. The `hf` command comes with
`pip install huggingface_hub`.

### ECCV (`test_eccv`)

The [ECCV 2026 CAD Challenge data](https://huggingface.co/datasets/jingwei-xu-00/eccv2026-cad-challenge-data)
has no dimensions on its drawings and normalizes its STEP targets. The pairs
come from its train split, the only one with targets. [dim_drawer](dim_drawer/README.md)
adds dimensions to the drawings and scales the targets to the dimensioned
millimetres.

```bash
ids=$(cat data/test_eccv_indices.txt)
hf download jingwei-xu-00/eccv2026-cad-challenge-data --repo-type dataset --local-dir eccv \
    $(for id in $ids; do echo train/techdraw/dxf/$id.dxf train/target_step/$id.step; done)
mkdir -p data/test_eccv/techdraw_undimensioned data/test_eccv/target_step_scaled
cp eccv/train/techdraw/dxf/*.dxf data/test_eccv/techdraw_undimensioned/
cp eccv/train/target_step/*.step data/test_eccv/target_step_scaled/
python -m dim_drawer data/test_eccv/techdraw_undimensioned/*.dxf --out data/test_eccv/techdraw
python -m dim_drawer.scale_step --step-dir data/test_eccv/target_step_scaled \
    --dxf-dir data/test_eccv/techdraw_undimensioned --out data/test_eccv/target_step
```

### IterCAD-Bench (`test_itercad`)

The pairs come from IterCAD-Draw in the
[IterCAD data](https://huggingface.co/datasets/KnowledgeXLab/IterCAD_Data)
(5.6 GB of tar shards). Its drawings are dimensioned at the scale of its
CadQuery references, so each reference is that program's result `r`, exported
to STEP.

```bash
ids=$(cat data/test_itercad_indices.txt)
hf download KnowledgeXLab/IterCAD_Data --repo-type dataset --local-dir itercad
for shard in itercad/data/*.tar; do tar -xf "$shard" -C itercad; done
src=itercad/benchmark/IterCAD-Draw_1k
mkdir -p data/test_itercad/techdraw data/test_itercad/target_step
for id in $ids; do cp $src/images/$id.png data/test_itercad/techdraw/; done
python - $src $ids <<'EOF'
import sys
import cadquery as cq
src, *ids = sys.argv[1:]
for id in ids:
    scope = {}
    exec(open(f"{src}/code/{id}.py").read(), scope)
    cq.exporters.export(scope["r"], f"data/test_itercad/target_step/{id}.step")
EOF
```

### Ortho2CAD (`test_ortho2cad_f360_mdim`)

The pairs come from the Fusion 360 manual-dimensions test set in `inference.zip`
of the [Ortho2CAD drawings](https://huggingface.co/datasets/AdityaJoglekar/Ortho2CAD_Orthographic_Drawings).
Its drawings and targets are already in millimetres, and the drawings use
first-angle projection.

```bash
ids=$(cat data/test_ortho2cad_f360_mdim_indices.txt)
hf download AdityaJoglekar/Ortho2CAD_Orthographic_Drawings inference.zip --repo-type dataset --local-dir ortho2cad
unzip -q ortho2cad/inference.zip "inference/test100_images_f360_mdim/*" "inference/test100_gt_steps_f360/*" -d ortho2cad
mkdir -p data/test_ortho2cad_f360_mdim/techdraw data/test_ortho2cad_f360_mdim/target_step
for id in $ids; do
  cp ortho2cad/inference/test100_images_f360_mdim/$id.png data/test_ortho2cad_f360_mdim/techdraw/
  cp ortho2cad/inference/test100_gt_steps_f360/$id.step data/test_ortho2cad_f360_mdim/target_step/
done
```

## License

The code is released under the [Apache License 2.0](LICENSE). The benchmark data
keep the licenses of their sources, listed under [Data](#data).
