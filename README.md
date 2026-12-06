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

## Data

The evaluation subsets of ECCV, IterCAD-Bench and Ortho2CAD go under `data/`,
next to `zeroshot/`. Each input preset in
[`zeroshot/configs/input/`](zeroshot/configs/input/) names the drawing and
reference STEP files it reads.

<!-- TODO(release): download link and how the subsets were built. -->

## Environments

Run the setup from this directory on Linux with Conda. Sandboxed CAD execution
requires Bubblewrap (`bwrap`) and working user namespaces.

```bash
conda create -y -n drawing2cad -c conda-forge python=3.12 pip cadquery ocp=7.9.3.1 pythonocc-core pyvista
conda activate drawing2cad
python -m pip install -r requirements.txt
```

Then follow the [run guide](zeroshot/README.md) to choose a model, run the
harness or a baseline, and score the results.
