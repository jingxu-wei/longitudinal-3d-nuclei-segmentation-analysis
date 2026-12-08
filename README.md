# nuclei_analysis_Jplus.py

3D nucleus segmentation pipeline for Jplus confocal microscopy images (`.nd2`), covering
preprocessing, groove-angle detection, axis alignment, scaffold/groove boundary detection,
nucleus enhancement, watershed segmentation and nucleus analysis (volume, sphericity,
inter-nucleus distance, contact counting).

This version supports batch processing (single file or a whole folder), a normal/debug output
mode, and a tunable contrast-enhancement parameter.

## Requirements

Same dependencies as the rest of the pipeline: `nd2`, `napari`, `numpy`, `matplotlib`, `opencv
(cv2)`, `scikit-image`, `scipy`, `scikit-learn`, `tifffile`, `tqdm`, plus the project's own
modules (`utiles`, `_0_pre_treatement`, `_1_find_axes`, `_3_enhancement`, `_5_watershed`,
`_6_analysis`).

`utiles.py` must expose a function named `find_groove_angle_using_fileName(filepath)` that
returns the groove angle parsed from the Jplus filename convention (angle token
`45`/`90`/`180` bounded by hyphens, e.g. `...actine-45-800nm.nd2`). **The current import line in
the script does not import this name — see "Known issues" below.**

## Usage

```bash
# single file
python nuclei_analysis_Jplus.py -f path/to/image.nd2

# every .nd2 file in a folder
python nuclei_analysis_Jplus.py -d path/to/folder

# debug mode (see "Output" below)
python nuclei_analysis_Jplus.py -f path/to/image.nd2 -g

# custom enhancement strength (default 0.1)
python nuclei_analysis_Jplus.py -f path/to/image.nd2 -a 0.25

# force all results into one shared output folder instead of next to the inputs
python nuclei_analysis_Jplus.py -d path/to/folder -o path/to/output
```

### Arguments

| Flag | Long form | Required | Default | Description |
|---|---|---|---|---|
| `-f <file>` | `--file` (broken, see Known issues — use `-f`) | one of `-f`/`-d` | — | Path to a single `.nd2` file to process |
| `-d <dir>` | `--directory` (broken, see Known issues — use `-d`) | one of `-f`/`-d` | — | Folder containing `.nd2` files to process in batch |
| `-o <dir>` | `--output-directory` (broken, see Known issues — use `-o`) | no | none (automatic) | Overrides the output location; see "Where results are saved" |
| `-g` | `--debug` | no | off (normal mode) | Enables debug mode: saves all intermediate views/`.tif` files in addition to the final result |
| `-a <value>` | `--alpha` | no | `0.1` | Contrast-enhancement strength passed to `contrast(...)` |
| `-h` | `--help` | no | — | Exits immediately (no help text is printed) |

## Where results are saved

- **Default (no `-o`):** a new folder named `<image_filename>_details` is created **next to the
  input file**, e.g. `data/myfile.nd2` → `data/myfile.nd2_details/`.
- **With `-o <dir>`:** all images' results are grouped under `<dir>/<image_filename>_details/`
  instead.

Each image gets its own independent `_details` folder — running on a folder of N images produces
N such folders, each self-contained. There is no cross-image summary (unlike the J0 pipeline,
which writes one shared Excel file with one sheet per image).

## Output — normal vs debug mode

Inside each `<image_filename>_details/` folder:

**Always saved (normal and debug mode):**

| Path | Content |
|---|---|
| `13 final_segmentation/` | Final segmentation 2D view, plus `segmentation_summary.json` (counts of skipped/recovered components per re-segmentation pass) |
| `final_output.tif` | Final labelled 3D segmentation image |
| `14 nuclei_analysis_results/` | Output of `nuclei_analysis(...)`: volume, sphericity, inter-nucleus distances, density, contacts |

**Debug mode only (`-g`) — additional intermediate outputs:**

| Path | Content |
|---|---|
| `0 original image/` | 2D views of the raw nuclei/membrane channels |
| `1 rescaled/` | 2D views of rescaled + Gaussian-blurred nuclei/membrane |
| `2 binary_membranes/` | 2D view of the binarized membrane |
| `3 double_rotated/` | 2D views of the membrane/nuclei after the double rotation (phi, theta) |
| `4 image_nuclei_z0x0/` | 2D view of the nuclei with the (z0, x0) axis origin marked |
| ` scaffold_mask/`, ` scaffold_valid/`, ` scaffold_real/` | 2D views of the three scaffold-mask construction stages |
| `5 filled_scaffold/` | 2D view of the filled scaffold mask |
| `6 final_mask_3d/` | 2D view of the final groove-boundary mask |
| `membrane_with_boundary_lines_and_mask.png`, `nuclei_with_boundary_lines_and_mask.png` | Matplotlib figures showing the RANSAC boundary line and (x0, z0) overlaid on the membrane/nuclei max-projection |
| `7 nucleus_in_scaffold/` | 2D view of the nucleus restricted to the scaffold region |
| `8 enhanced_nucleus/` | 2D view of the contrast-enhanced nucleus |
| `9 blurred_enhanced_nucleus/` | 2D view of the blurred enhanced nucleus |
| `10 morhology_opening_closing/` | 2D view after morphological opening + closing |
| `11 treated_binary_image/` | 2D view of the Otsu-binarized image |
| `12 binary_labelled_img/` | 2D view of the labelled connected components, plus `binary_output.tif` |
| `13 final_segmentation/pass{N}_segmentation` | Intermediate labelled-image view for each re-segmentation pass |
| `15 detail_3D/` | Intermediate 3D `.tif` snapshots at nearly every stage: `image_nuclei.tif`, `image_membrane.tif`, `rescaled_nulcei.tif`, `rescaled_nulcei_blurred.tif`, `rescaled_membrane_blurred.tif`, `scaffold.tif`, `final_mask_3d.tif` (only when angle ≠ 180°), `nucleus_real.tif`, `total_enhanced_nucleus.tif`, `closing.tif`, `treated_binary_image.tif`, `pass1_labelled_img.tif`, `pass{N}_labelled_img.tif` |