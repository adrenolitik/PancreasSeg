"""PancreasSeg — сегментация поджелудочной железы на КТ с помощью FennecSeg.

FennecSeg: https://github.com/adrenolitik/FennecSeg
Модель abdomen14 сегментирует 14 структур брюшной полости. Программа запускает её,
оставляет только поджелудочную железу и сохраняет бинарную маску на сетке и в
ориентации входного скана: 1 = поджелудочная железа, 0 = фон.

Установка (рекомендуется NVIDIA GPU; CPU работает, но медленнее):
  pip install "pancreas-seg @ git+https://github.com/adrenolitik/PancreasSeg"
Для CPU без NVIDIA GPU сначала поставьте CPU-сборку PyTorch:
  pip install torch --index-url https://download.pytorch.org/whl/cpu

Примеры:
  pancreasseg info
  pancreasseg predict scan.nii.gz -o pancreas.nii.gz
  pancreasseg predict dicom_folder/ -o masks/
  pancreasseg predict scans/*.nii.gz -o masks/ --json
  pancreasseg predict scan.nii.gz -o pancreas.nii.gz --device cpu --min-mm3 0 --no-lcc
  pancreasseg radiomics scan.nii.gz -m pancreas.nii.gz -o features.csv

Вход: NIfTI, папка DICOM, NRRD или MHA. Выход: NIfTI uint8 с маской поджелудочной железы.
Для команды radiomics нужен PyRadiomics (см. README).
Это исследовательский инструмент, а не медицинское устройство.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from . import __version__

PANCREAS = "pancreas"
DEFAULT_MODEL = "abdomen14"
MODEL_HELP = "модель FennecSeg: имя, имя@версия или локальная папка (по умолчанию abdomen14)"
INSTALL_HINT = (
    'Установите PancreasSeg:\n'
    '    pip install "pancreas-seg @ git+https://github.com/adrenolitik/PancreasSeg"\n'
    'Для CPU без NVIDIA GPU сначала поставьте CPU-сборку PyTorch:\n'
    '    pip install torch --index-url https://download.pytorch.org/whl/cpu'
)
RADIOMICS_HINT = (
    'Для команды radiomics нужен PyRadiomics:\n'
    '    pip install pyradiomics\n'
    'Если на Python 3.12+ сборка из PyPI не работает, поставьте готовые колёса:\n'
    '    pip install --find-links https://github.com/steubk/pyradiomics/releases/expanded_assets/prebuilt-fix-py312 pyradiomics'
)


def _require_fennecseg():
    """Импортировать fennecseg или остановиться с понятной инструкцией."""
    try:
        import fennecseg
    except ImportError as exc:
        raise SystemExit(f"Не удалось импортировать fennecseg ({exc}).\n{INSTALL_HINT}") from exc
    return fennecseg


def _stem(path: str) -> str:
    """Имя скана без расширения (для папки DICOM — имя папки)."""
    p = Path(path)
    if p.is_dir():
        return p.name
    name = p.name
    for ext in (".nii.gz", ".nii", ".nrrd", ".mha", ".mhd", ".dcm"):
        if name.endswith(ext):
            return name[: -len(ext)]
    return p.stem


def _device(name: str):
    """Устройство PyTorch: auto (CUDA, иначе CPU), cuda или cpu."""
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Устройство cuda недоступно: NVIDIA GPU не найден. Используйте --device cpu или auto.")
    return torch.device(name)


def find_pancreas_label(labels: dict) -> int:
    """ID метки поджелудочной железы в таблице меток модели {id: имя}."""
    for label_id, name in labels.items():
        if str(name).strip().lower() == PANCREAS:
            return int(label_id)
    available = ", ".join(sorted(str(name) for name in labels.values()))
    raise SystemExit(
        f"В модели нет структуры '{PANCREAS}'. Доступные структуры: {available}. "
        "Укажите модель, которая сегментирует поджелудочную железу (например, abdomen14)."
    )


def pancreas_mask(seg_image, label_id: int, label_value: int = 1):
    """Оставить из многоклассовой сегментации только поджелудочную железу."""
    import nibabel as nib
    import numpy as np

    arr = np.asanyarray(seg_image.dataobj)
    mask = ((arr == label_id) * label_value).astype(np.uint8)
    header = seg_image.header.copy()
    header.set_data_dtype(np.uint8)
    return nib.Nifti1Image(mask, seg_image.affine, header)


def _require_radiomics():
    """Импортировать PyRadiomics или остановиться с понятной инструкцией."""
    try:
        from radiomics import featureextractor
    except ImportError as exc:
        raise SystemExit(f"Не удалось импортировать PyRadiomics ({exc}).\n{RADIOMICS_HINT}") from exc
    return featureextractor


def _nib_to_sitk(img):
    """Перевести изображение nibabel в SimpleITK с той же геометрией."""
    import SimpleITK as sitk
    import numpy as np

    arr = np.asanyarray(img.dataobj)
    if arr.ndim != 3:
        raise ValueError(f"ожидается 3D-изображение, получено {arr.shape}")
    out = sitk.GetImageFromArray(np.ascontiguousarray(arr.transpose(2, 1, 0)))
    aff = np.asarray(img.affine, dtype=float)
    flip = np.diag([-1.0, -1.0, 1.0])
    lps = flip @ aff[:3, :3]
    spacing = np.linalg.norm(lps, axis=0)
    out.SetSpacing([float(s) for s in spacing])
    out.SetOrigin([float(v) for v in (flip @ aff[:3, 3])])
    out.SetDirection([float(v) for v in (lps / spacing).ravel()])
    return out


def load_pancreas_model(fennecseg, spec: str, device: str):
    """Загрузить модель FennecSeg и найти в ней метку поджелудочной железы."""
    import torch

    dev = _device(device)
    torch.backends.cudnn.benchmark = dev.type == "cuda"
    try:
        model = fennecseg.load(spec, device=dev)
    except FileNotFoundError as exc:
        raise SystemExit(f"Не удалось загрузить модель '{spec}': {exc}") from exc
    except PermissionError as exc:
        raise SystemExit(f"Нет доступа к модели '{spec}': {exc}") from exc
    label_id = find_pancreas_label(model.labels)
    return model, label_id, dev


# --------------------------------------------------------------------------- #
# Команды
# --------------------------------------------------------------------------- #

def cmd_info(args) -> int:
    fennecseg = _require_fennecseg()
    model, label_id, _ = load_pancreas_model(fennecseg, args.model, "cpu")
    print(model.describe())
    print(f"  поджелудочная железа: метка модели {label_id}")
    post = model.manifest.get("postprocess", {})
    name = model.labels[label_id]
    lcc = name in post.get("largest_component", [])
    min_mm3 = post.get("min_component_mm3_by_structure", {}).get(name, post.get("min_component_mm3", 0))
    print(
        "  постобработка по умолчанию: "
        f"самая большая связная область — {'да' if lcc else 'нет'}, "
        f"минимальный фрагмент — {min_mm3} мм^3"
    )
    print("  Только для исследований; не медицинское устройство.")
    return 0


def cmd_predict(args) -> int:
    inputs = list(args.inputs)
    missing = [path for path in inputs if not Path(path).exists()]
    if missing:
        raise SystemExit("Входные данные не найдены: " + ", ".join(missing))

    fennecseg = _require_fennecseg()
    import nibabel as nib
    import numpy as np

    t0 = time.perf_counter()
    model, label_id, dev = load_pancreas_model(fennecseg, args.model, args.device)
    if not args.json:
        print(
            f"Модель: {model.manifest['name']} {model.manifest['version']} "
            f"(поджелудочная железа = метка {label_id}) на {dev}, "
            f"загрузка {time.perf_counter() - t0:.1f} с"
        )

    out = Path(args.output)
    single = len(inputs) == 1 and out.name.endswith((".nii", ".nii.gz"))
    (out.parent if single else out).mkdir(parents=True, exist_ok=True)

    names = [_stem(path) for path in inputs]
    if len(set(names)) < len(names):  # например, много <case>/ct.nii.gz — добавим имя папки
        names = [f"{Path(p).resolve().parent.name}_{n}" for p, n in zip(inputs, names)]

    results = []
    failures = []
    for path, name in zip(inputs, names):
        target = out if single else out / f"{name}_pancreas.nii.gz"
        t = time.perf_counter()
        try:
            img = fennecseg.read_image(path)
            if img.ndim != 3:
                raise ValueError(
                    f"ожидается 3D-КТ, получено изображение размерности {img.ndim} ({img.shape})"
                )
            seg = fennecseg.predict(
                model,
                img,
                patch=args.patch,
                step=args.step,
                lcc=args.lcc,
                min_mm3=args.min_mm3,
            )
            mask_img = pancreas_mask(seg, label_id, args.label_value)
            nib.save(mask_img, target)
        except Exception as exc:  # noqa: BLE001 - ошибка одного скана не должна останавливать остальные
            failures.append({"input": path, "error": f"{type(exc).__name__}: {exc}"})
            print(f"! {name}: {type(exc).__name__}: {exc}", file=sys.stderr)
            continue

        elapsed = time.perf_counter() - t
        voxels = int(np.count_nonzero(np.asanyarray(mask_img.dataobj)))
        voxel_mm3 = float(np.prod(seg.header.get_zooms()[:3]))
        volume_ml = voxels * voxel_mm3 / 1000.0
        row = {
            "input": path,
            "output": str(target),
            "voxels": voxels,
            "volume_ml": round(volume_ml, 3),
            "seconds": round(elapsed, 2),
            "found": voxels > 0,
        }
        results.append(row)
        if not args.json:
            note = "" if voxels else "  ! поджелудочная железа не найдена (сохранена пустая маска)"
            print(f"{name}: {elapsed:.2f} с, {voxels} вокс., {volume_ml:.1f} мл -> {target}{note}")

    if args.json:
        payload = {
            "model": {
                "name": model.manifest["name"],
                "version": model.manifest["version"],
                "pancreas_label_id": label_id,
            },
            "results": results,
            "failures": failures,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    if failures:
        print(f"Не удалось обработать сканов: {len(failures)}.", file=sys.stderr)
        return 1
    return 0


def cmd_radiomics(args) -> int:
    fennecseg = _require_fennecseg()
    featureextractor = _require_radiomics()
    import nibabel as nib
    import numpy as np
    import SimpleITK as sitk

    img = fennecseg.read_image(args.scan)
    if img.ndim != 3:
        raise SystemExit(f"{args.scan}: ожидается 3D-КТ, получено {img.shape}")
    mask_img = nib.load(args.mask)
    if mask_img.shape != img.shape or not np.allclose(mask_img.affine, img.affine, atol=1e-3):
        raise SystemExit(
            "Маска не совпадает с КТ по форме или аффину. "
            "Используйте маску, которую PancreasSeg сохранил для этого скана."
        )
    mask_arr = (np.asanyarray(mask_img.dataobj) == args.label_value).astype(np.uint8)
    voxels = int(mask_arr.sum())
    if not voxels:
        raise SystemExit(f"В маске нет вокселей с меткой {args.label_value}.")

    image_sitk = _nib_to_sitk(img)
    mask_sitk = sitk.GetImageFromArray(np.ascontiguousarray(mask_arr.transpose(2, 1, 0)))
    mask_sitk.CopyInformation(image_sitk)

    extractor = featureextractor.RadiomicsFeatureExtractor(args.param_file)
    result = extractor.execute(image_sitk, mask_sitk, label=1)

    volume_ml = voxels * float(np.prod(mask_img.header.get_zooms()[:3])) / 1000.0
    row = {
        "scan": args.scan,
        "mask": args.mask,
        "label_value": args.label_value,
        "voxels": voxels,
        "volume_ml": round(volume_ml, 3),
    }
    for key, value in result.items():
        row[key] = value.item() if hasattr(value, "item") else value

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(f"{args.scan}: {voxels} вокс., {volume_ml:.1f} мл, {len(result)} признаков -> {out}")
    return 0


def _label_value(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = 0
    if not 1 <= value <= 255:
        raise argparse.ArgumentTypeError("ожидается целое число от 1 до 255")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="PancreasSeg",
        description=(
            "Сегментация поджелудочной железы на КТ с помощью FennecSeg "
            "(модель abdomen14). Сохраняет бинарную маску NIfTI на сетке входного скана."
        ),
        epilog=(
            "FennecSeg: https://github.com/adrenolitik/FennecSeg. "
            "Только для исследований; не медицинское устройство."
        ),
    )
    parser.add_argument("--version", action="version", version=f"PancreasSeg {__version__}")
    subparsers = parser.add_subparsers(dest="command")

    info_parser = subparsers.add_parser(
        "info", help="показать модель, метку поджелудочной железы и постобработку"
    )
    info_parser.add_argument("--model", default=DEFAULT_MODEL, help=MODEL_HELP)
    info_parser.set_defaults(fn=cmd_info)

    predict_parser = subparsers.add_parser(
        "predict", help="сегментировать поджелудочную железу"
    )
    predict_parser.add_argument(
        "inputs", nargs="+", help="КТ: файлы NIfTI/NRRD/MHA или папки DICOM-серий"
    )
    predict_parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="файл .nii.gz для одного скана или папка для нескольких сканов",
    )
    predict_parser.add_argument("--model", default=DEFAULT_MODEL, help=MODEL_HELP)
    predict_parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="auto (CUDA, иначе CPU), cuda или cpu (по умолчанию auto)",
    )
    predict_parser.add_argument(
        "--patch", type=int, default=None, help="размер окна (по умолчанию из модели)"
    )
    predict_parser.add_argument(
        "--step",
        type=float,
        default=None,
        help="шаг окна как доля окна (по умолчанию из модели)",
    )
    predict_parser.add_argument(
        "--lcc",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="оставить самую большую связную область (по умолчанию из модели)",
    )
    predict_parser.add_argument(
        "--min-mm3",
        type=float,
        default=None,
        help="удалять фрагменты меньше этого объёма в мм^3 (по умолчанию из модели; 0 = выключить)",
    )
    predict_parser.add_argument(
        "--label-value",
        type=_label_value,
        default=1,
        help="значение метки поджелудочной железы в выходной маске (по умолчанию 1)",
    )
    predict_parser.add_argument(
        "--json", action="store_true", help="вывести результат в JSON"
    )
    predict_parser.set_defaults(fn=cmd_predict)

    radiomics_parser = subparsers.add_parser(
        "radiomics", help="извлечь признаки PyRadiomics по КТ и маске поджелудочной железы"
    )
    radiomics_parser.add_argument(
        "scan", help="КТ: файл NIfTI/NRRD/MHA или папка DICOM-серии"
    )
    radiomics_parser.add_argument(
        "-m", "--mask", required=True, help="маска поджелудочной железы (NIfTI от PancreasSeg)"
    )
    radiomics_parser.add_argument(
        "-o", "--output", required=True, help="CSV-файл с признаками"
    )
    radiomics_parser.add_argument(
        "--label-value",
        type=_label_value,
        default=1,
        help="значение метки поджелудочной железы в маске (по умолчанию 1)",
    )
    radiomics_parser.add_argument(
        "--param-file",
        default=None,
        help="YAML-файл настроек PyRadiomics (по умолчанию стандартные)",
    )
    radiomics_parser.set_defaults(fn=cmd_radiomics)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 2
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
