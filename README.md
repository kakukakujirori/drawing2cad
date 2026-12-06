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
[input presets](zeroshot/configs/input/) read. Pairs whose drawing and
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
ids="000206 000220 000248 000264 000364
     000405 000728 000775 000785 000858
     000931 001014 001100 001167 001448
     001546 001664 001842 001882 001959
     002061 002315 003291 003554 004262
     004602 004736 004804 004871 004983
     005078 005242 005392 005483 005585
     005713 005923 006047 006223 006259
     006266 006482 006608 006616 006622
     006811 007486 007506 007547 008229"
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
ids="draw_0666 draw_0711 draw_0717 draw_0749 draw_0752
     draw_0782 draw_0927 draw_0929 draw_0930 draw_0937
     draw_0940 draw_0941 draw_0944 draw_0945 draw_0946
     draw_0947 draw_0949 draw_0950 draw_0951 draw_0954
     draw_0955 draw_0956 draw_0958 draw_0960 draw_0961
     draw_0963 draw_0964 draw_0965 draw_0966 draw_0968
     draw_0970 draw_0972 draw_0973 draw_0978 draw_0979
     draw_0980 draw_0982 draw_0984 draw_0985 draw_0986
     draw_0987 draw_0989 draw_0990 draw_0991 draw_0992
     draw_0993 draw_0996 draw_0998 draw_0999 draw_1000"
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
ids="100797_b7eaa569_0000 102410_f9877a7b_0003 111482_a3059019_0000
     119553_c436b288_0013 120872_5a39c4ca_0000 122579_2663ded3_0000
     123336_d21b9492_0000 127094_e79e6db8_0002 127274_6484a80b_0000
     130996_b842b511_0015 134013_9b4cfef2_0008 139155_1a724258_0000
     142764_e4f86a3b_0000 21233_05d745b4_0011 21803_8a36dcda_0017
     21940_6c2dac17_0003 22025_b77024b9_0005 22040_6461a147_0000
     22432_e4a51ee9_0006 22457_a6c2776f_0008 27725_5cceaeb7_0013
     28933_ac11416d_0000 30246_6e835e6d_0001 31245_b2c86b4e_0000
     33165_cec42ec5_0000 33967_0741e236_0002 36268_3c96c142_0005
     38260_2a31c6df_0012 39306_ee445998_0027 40176_01ed49ea_0003
     40519_55a097c6_0009 41501_b627682a_0019 41789_6056d5cf_0014
     42005_128e5c59_0000 45303_48d14b32_0016 48224_53cae924_0013
     50947_49287c16_0000 51336_33ff2eba_0005 51775_49ef614a_0006
     51895_5760b481_0006 53216_2857e8ac_0011 54077_dd26efde_0000
     54659_e1303e28_0003 55605_2f8bc12e_0050 56345_80dc7bcc_0001
     60716_dcd9370c_0002 60738_365811c2_0001 65211_73eab9de_0000
     70483_e8b5a756_0000 98397_d10953a3_0000"
hf download AdityaJoglekar/Ortho2CAD_Orthographic_Drawings inference.zip --repo-type dataset --local-dir ortho2cad
unzip -q ortho2cad/inference.zip "inference/test100_images_f360_mdim/*" "inference/test100_gt_steps_f360/*" -d ortho2cad
mkdir -p data/test_ortho2cad_f360_mdim/techdraw data/test_ortho2cad_f360_mdim/target_step
for id in $ids; do
  cp ortho2cad/inference/test100_images_f360_mdim/$id.png data/test_ortho2cad_f360_mdim/techdraw/
  cp ortho2cad/inference/test100_gt_steps_f360/$id.step data/test_ortho2cad_f360_mdim/target_step/
done
```
