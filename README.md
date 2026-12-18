# PancreasSeg

PancreasSeg segments the pancreas on a CT scan with the compact 3D model
[FennecSeg](https://github.com/adrenolitik/FennecSeg) (`abdomen14`). It runs the full model and
keeps only the pancreas. The output is a binary NIfTI mask (`1` = pancreas, `0` = background)
on the input grid and in the input orientation.

Supports NIfTI, DICOM series folders, NRRD and MHA. A scan can be processed in one file or in a
batch.

## Install

Python 3.10 or newer is needed. An NVIDIA GPU is recommended; CPU works, but is slower.

On a machine with an NVIDIA GPU:

```bash
pip install "pancreas-seg @ git+https://github.com/adrenolitik/PancreasSeg"
```

For CPU only, install the CPU build of PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "pancreas-seg @ git+https://github.com/adrenolitik/PancreasSeg"
```

FennecSeg is installed with PancreasSeg. The `abdomen14` model is downloaded on first use and
cached.

## Usage

```bash
pancreasseg info
pancreasseg predict scan.nii.gz -o pancreas.nii.gz
pancreasseg predict dicom_folder/ -o masks/
pancreasseg predict scans/*.nii.gz -o masks/ --json
pancreasseg predict scan.nii.gz -o pancreas.nii.gz --device cpu --patch 96
pancreasseg radiomics scan.nii.gz -m pancreas.nii.gz -o features.csv
```

For one scan, `-o` ending in `.nii.gz` is the output mask. Otherwise `-o` is a folder, and each
scan is saved as `<scan>_pancreas.nii.gz`.

`PancreasSeg` can also be run as a module: `python -m pancreasseg`.

### Options

| Option | Meaning |
|--------|---------|
| `--model` | FennecSeg model: name, `name@version` or a local folder (default `abdomen14`) |
| `--device` | `auto` (CUDA, else CPU), `cuda` or `cpu` (default `auto`) |
| `--patch` | window size (default from the model, 160 for `abdomen14`) |
| `--step` | window step as a fraction of the window (default from the model) |
| `--lcc` / `--no-lcc` | keep the largest connected region (default from the model) |
| `--min-mm3` | drop pieces smaller than this volume in mm³ (default from the model; `0` turns it off) |
| `--label-value` | value of the pancreas label in the mask (default `1`; `7` is the TotalSegmentator id) |
| `--json` | print the result as JSON |

FennecSeg post-processing stays on by default: the largest connected piece is kept and pieces
under 337.5 mm³ are removed. Use `--no-lcc --min-mm3 0` to turn it off.

On a machine with little RAM, use a smaller window, for example `--patch 96`. The time and the
result can differ from the default window.

### Radiomics features

`pancreasseg radiomics` extracts PyRadiomics features from the pancreas mask. Install
PyRadiomics first:

```bash
pip install pyradiomics
pancreasseg radiomics scan.nii.gz -m pancreas.nii.gz -o features.csv
```

The CSV has one row with the scan, mask, label value, voxel count, volume in millilitres,
diagnostics and PyRadiomics features. Use `--label-value 7` if the mask uses the TotalSegmentator
id, and `--param-file settings.yaml` for custom PyRadiomics settings.

PyRadiomics 3.1.0 may not build from PyPI on Python 3.12+. In that case install prebuilt wheels:

```bash
pip install --find-links https://github.com/steubk/pyradiomics/releases/expanded_assets/prebuilt-fix-py312 pyradiomics
```

## Output

The mask has the shape, affine, orientation and voxel spacing of the input scan. The data type is
`uint8`. For each scan, PancreasSeg reports the number of voxels, the mask volume in millilitres
and the time.

## Limitations

`abdomen14` segments 14 structures of the abdomen, including the pancreas. It is trained on
TotalSegmentator data and can make mistakes on scans with tumours, after surgery or with unusual
anatomy. This is a research tool, not a medical device. Do not use it for diagnosis or for
decisions about a patient.

## Citation

If you use PancreasSeg, cite it using [CITATION.cff](CITATION.cff). Also cite FennecSeg and
TotalSegmentator (see below).

## Credits and license

- Uses [FennecSeg](https://github.com/pycadd/FennecSeg) and its `abdomen14` model
  (Apache-2.0, see the FennecSeg repository).
- Models were trained on the TotalSegmentator dataset (CC BY 4.0): Wasserthal J. et al.,
  *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images*,
  Radiology: Artificial Intelligence, 2023, doi:10.1148/ryai.230024.
- PancreasSeg is licensed under MIT; see [LICENSE](LICENSE).

Русская версия: [README_RU.md](README_RU.md).
