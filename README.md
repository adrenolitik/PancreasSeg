# PancreasSeg

PancreasSeg сегментирует поджелудочную железу на КТ с помощью компактной 3D-модели
[FennecSeg](https://github.com/adrenolitik/FennecSeg) (`abdomen14`). Программа запускает полную
модель и оставляет только поджелудочную железу. На выходе бинарная маска NIfTI
(`1` = поджелудочная железа, `0` = фон) на сетке и в ориентации входного скана.

Поддерживаются NIfTI, папки DICOM-серий, NRRD и MHA. Можно обработать один скан или папку
сканов.

## Установка

Нужен Python 3.10 или новее. Рекомендуется NVIDIA GPU; на CPU программа работает, но медленнее.

На машине с NVIDIA GPU:

```bash
pip install "pancreas-seg @ git+https://github.com/adrenolitik/PancreasSeg"
```

Для работы только на CPU сначала поставьте CPU-сборку PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install "pancreas-seg @ git+https://github.com/adrenolitik/PancreasSeg"
```

FennecSeg ставится вместе с PancreasSeg. Модель `abdomen14` скачивается при первом запуске и
кэшируется.

## Использование

```bash
pancreasseg info
pancreasseg predict scan.nii.gz -o pancreas.nii.gz
pancreasseg predict dicom_folder/ -o masks/
pancreasseg predict scans/*.nii.gz -o masks/ --json
pancreasseg predict scan.nii.gz -o pancreas.nii.gz --device cpu --patch 96
pancreasseg radiomics scan.nii.gz -m pancreas.nii.gz -o features.csv
```

Для одного скана `-o` с расширением `.nii.gz` задаёт файл маски. В остальных случаях `-o` —
папка, и каждый скан сохраняется как `<скан>_pancreas.nii.gz`.

Программу можно запускать как модуль: `python -m pancreasseg`.

### Параметры

| Параметр | Значение |
|----------|----------|
| `--model` | модель FennecSeg: имя, `имя@версия` или локальная папка (по умолчанию `abdomen14`) |
| `--device` | `auto` (CUDA, иначе CPU), `cuda` или `cpu` (по умолчанию `auto`) |
| `--patch` | размер окна (по умолчанию из модели, для `abdomen14` — 160) |
| `--step` | шаг окна как доля окна (по умолчанию из модели) |
| `--lcc` / `--no-lcc` | оставить самую большую связную область (по умолчанию из модели) |
| `--min-mm3` | удалять фрагменты меньше этого объёма в мм³ (по умолчанию из модели; `0` — выключить) |
| `--label-value` | значение метки поджелудочной железы в маске (по умолчанию `1`; `7` — ID как в TotalSegmentator) |
| `--json` | вывести результат в JSON |

Постобработка FennecSeg включена по умолчанию: остаётся самая большая связная область,
фрагменты меньше 337.5 мм³ удаляются. Отключить её: `--no-lcc --min-mm3 0`.

На машине с небольшим объёмом ОЗУ используйте меньшее окно, например `--patch 96`. Время
работы и результат могут отличаться от окна по умолчанию.

### Признаки радиомики

`pancreasseg radiomics` извлекает признаки PyRadiomics по маске поджелудочной железы. Сначала
поставьте PyRadiomics:

```bash
pip install pyradiomics
pancreasseg radiomics scan.nii.gz -m pancreas.nii.gz -o features.csv
```

В CSV одна строка: скан, маска, значение метки, число вокселей, объём в миллилитрах,
диагностика и признаки PyRadiomics. Флаг `--label-value 7` нужен, если в маске ID как в
TotalSegmentator; `--param-file settings.yaml` задаёт свои настройки PyRadiomics.

PyRadiomics 3.1.0 может не собраться из PyPI на Python 3.12+. Тогда поставьте готовые колёса:

```bash
pip install --find-links https://github.com/steubk/pyradiomics/releases/expanded_assets/prebuilt-fix-py312 pyradiomics
```

## Выход

Маска имеет форму, аффин, ориентацию и шаг вокселей входного скана. Тип данных — `uint8`.
Для каждого скана PancreasSeg показывает число вокселей, объём маски в миллилитрах и время
работы.

## Ограничения

`abdomen14` сегментирует 14 структур брюшной полости, включая поджелудочную железу. Модель
обучена на данных TotalSegmentator и может ошибаться на сканах с опухолями, после операций
или при необычной анатомии. Это исследовательский инструмент, а не медицинское устройство.
Не используйте его для диагностики и решений о лечении пациента.

## Цитирование

Если вы используете PancreasSeg, цитируйте его через [CITATION.cff](CITATION.cff). Также
цитируйте FennecSeg и TotalSegmentator (см. ниже).

## Благодарности и лицензия

- Использует [FennecSeg](https://github.com/pycadd/FennecSeg) и модель `abdomen14`
  (Apache-2.0, см. репозиторий FennecSeg).
- Модели обучены на наборе TotalSegmentator (CC BY 4.0): Wasserthal J. et al.,
  *TotalSegmentator: Robust Segmentation of 104 Anatomic Structures in CT Images*,
  Radiology: Artificial Intelligence, 2023, doi:10.1148/ryai.230024.
- PancreasSeg распространяется под лицензией MIT; см. [LICENSE](LICENSE).

English version: [README_EN.md](README_EN.md).
