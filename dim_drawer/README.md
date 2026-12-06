# dim_drawer

Adds dimensions to geometry-only DXF drawings and renders them to PNG.
The ECCV subset includes the original drawings in
`data/test_eccv/techdraw_undimensioned/`, the dimensioned DXFs and PNGs in
`data/test_eccv/techdraw/`, and the millimetre-scale reference STEP files in
`data/test_eccv/target_step/`.

## Add dimensions to a DXF

Activate the environment and run from the repository root. This example
annotates one of the original ECCV drawings. [Environment setup](../README.md#environments)

```bash
conda activate drawing2cad
python -m dim_drawer data/test_eccv/techdraw_undimensioned/000364.dxf \
  --out "$(mktemp -d)"
```

Writes `<stem>_dim.dxf` and `<stem>_dim.png` per input. The DXF is the source
document with DIMENSION entities added on a `DIM_DRAWER` layer; splines,
ellipses, polylines and block references stay as they are and no existing entity
is edited. `--seed` selects the annotation style (one per drawing,
reproducible), `--dpi` and `--text-height` override render resolution and text
size.

```python
from dim_drawer import annotate

dxf, png, n_dims, n_views, line_style = annotate("part.dxf", "out/", seed=0)
```

## Match STEP scale to the ECCV drawings

`data/test_eccv/target_step_scaled/` contains the normalized input STEP files.
`scale_step` pairs each `<id>.step` with `<id>.dxf` in
`techdraw_undimensioned/`. The example writes the recomputed millimetre-scale
targets to a temporary directory.

```bash
out_dir=$(mktemp -d)
python -m dim_drawer.scale_step \
  --step-dir data/test_eccv/target_step_scaled \
  --dxf-dir data/test_eccv/techdraw_undimensioned \
  --out "$out_dir"
printf 'Scaled STEP files are in %s\n' "$out_dir"
```

Each part gets one uniform scale fitted to all six view extents. The exported
STEP is read back and checked against every view within `--tolerance-mm`
(default 0.01 mm) before it replaces the output; input STEPs are preserved.
This assumes the third-angle front XY / top XZ / right ZY arrangement.
Parts that fail a check are skipped and printed as `<stem>: skipped: <reason>`.
A skipped part keeps any earlier output, so write to an empty `--out`.

Run the regression check with `python -m dim_drawer.test_geometry`.

## How it works

1. `extract.py` — flattens the drawing to line/circle/arc records for analysis
   only, expanding blocks and polylines and splitting off dashed linetypes. The
   source document is not rebuilt from these. Center lines and center-mark
   blocks remain in the drawing but are excluded from measurements.
2. `views.py` — splits front, top and right at the widest whitespace bands whose
   views share their third-angle extents; other layouts raise `ValueError`.
3. `placement.py` — per view, picks overall extents, significant axis-aligned
   edges, hole diameters and arc radii, and places them on the side facing away
   from the sheet centroid. Edge grouping preserves the actual anchor coordinates.
4. `dimensions.py` — draws the DIMENSION entities into the source document. Each
   one is rendered, its real text box read back from the generated block, and
   undone if it collides with something already placed.

Style is randomised per drawing: arrow blocks, text style, decimal separator,
optional `mm` suffix and background fill. Dimensions use two decimal places
(trailing zeros omitted) to keep the displayed values within 0.005 drawing units.
Line weight (ISO 128 groups
0.25/0.35/0.5/0.7 mm at 2:1 thick-to-thin) and dash length are applied through a
render-time property override, so they vary per drawing without the DXF
recording them.

## Limits

- Dimensions measure the DXF geometry with `DIMLFAC=1`, rounded to two decimal
  places. Nothing simulates manufacturing tolerances.
- Arc radius candidates are selected without a minimum sweep angle.
- Radius dimensions use the ARC radii stored in the DXF. In drawings such as
  `005154` and `001546`, arcs approximate projected ellipses, so these values
  differ from the radii of the corresponding 3D circles.
- Only text boxes and view bounding boxes are collision-checked, so dimension
  and extension lines can still cross a label.
- No title block, section views, GD&T or surface finish symbols.

## Credit

The dimension style vocabulary and the font table come from
[ParaCAD](https://www.modelscope.cn/datasets/yuwenbonnie/ParaCAD_dataset)
(`dxfWriter_cyw_white.py`, Apache-2.0). Its dimension *selection* is not reused:
it pairs random endpoints, which suits a single sketch but spans two projections
on a multi-view drawing.
