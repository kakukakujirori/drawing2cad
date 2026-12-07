# From Emergent Trajectories to Actionable Harnesses: Zero-Shot Drawing-to-CAD Reconstruction with Local VLMs

<!-- TODO(release): authors, paper link and BibTeX once the paper is public. -->

## Abstract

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
| [`analysis/`](#trace-analysis) | The Section 3 trace annotations and the script that plots them |
| [`data/`](#data) | Sample IDs of the benchmarks and the script that builds them |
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
lists their sample IDs. Pairs whose drawing and reference CAD disagree were
removed, and every reference is a single solid. The ECCV pairs were sampled
uniformly at random; for IterCAD-Bench and the Ortho2CAD Fusion 360
manual-dimensions set, more complex parts were preferred so that their
complexity comes closer to the ECCV subset.

```bash
python data/prepare.py
```

[`data/prepare.py`](data/prepare.py) downloads each source from Hugging Face and
writes its preset directory. Name presets to build only those, for example
`python data/prepare.py test_eccv`.

| Preset | Source | What the script does |
| --- | --- | --- |
| `test_eccv` | [ECCV 2026 CAD Challenge data](https://huggingface.co/datasets/jingwei-xu-00/eccv2026-cad-challenge-data), train split | Its drawings carry no dimensions and its STEP targets are normalized. [dim_drawer](dim_drawer/README.md) adds dimensions to the drawings and scales the targets to the dimensioned millimetres. |
| `test_itercad` | [IterCAD data](https://huggingface.co/datasets/KnowledgeXLab/IterCAD_Data) (5.6 GB), IterCAD-Draw | Its drawings are dimensioned at the scale of its CadQuery references; the script exports each reference's result `r` to STEP. |
| `test_ortho2cad_f360_mdim` | [Ortho2CAD drawings](https://huggingface.co/datasets/AdityaJoglekar/Ortho2CAD_Orthographic_Drawings), `inference.zip` | Copies the Fusion 360 manual-dimensions drawings and targets, both in millimetres; the drawings use first-angle projection. |

Each dataset keeps its own license: the ECCV data carries per-model Thingiverse
Creative Commons licenses, IterCAD is Apache-2.0, and Ortho2CAD derives from the
[Fusion 360 Gallery](https://github.com/AutodeskAILab/Fusion360GalleryDataset),
which is limited to non-commercial research.

## Inference

Once the data is organized, follow the [run guide](zeroshot/README.md) under `zeroshot/`.

## Trace analysis

`analysis/` contains the Section 3 Episode and Move annotations, the codebook,
the Stage A extraction protocol, and the plotting script. Run

```bash
python analysis/plot_review2.py
```

to draw the Section 3 figure and the Appendix A figures into `analysis/figures/`;
`--only appendix` draws the Appendix A figures alone.

## License

The code is released under the [Apache License 2.0](LICENSE). The benchmark data
keep the licenses of their sources, listed under [Data](#data).
