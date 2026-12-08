"""Putanje i podaci o računaru nezavisni od platforme."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform

from .dataset_cache import prepare_local_dataset

#prepoznaje gde se projekat izvršava na osnovu sistemskih promenljivih i karakterističnih direktorijuma
#posto imam 2 opcije kaggle i colab mora da trening bude nezavisan od ta 2 konkretno
def detect_environment() -> str:
    if os.environ.get('COLAB_RELEASE_TAG') or Path('/content').is_dir():
        return 'colab'
    if os.environ.get('KAGGLE_KERNEL_RUN_TYPE') or Path('/kaggle/input').is_dir():
        return 'kaggle'
    return 'local'


def prepare_paths(dataset_source: Path, output_root: Path, *, local_dataset=None,
                  verify_source=False) -> tuple[Path, Path]:
    """Ponovo koristi proverenu lokalnu kopiju; izvorni dataset se ne menja.

    Izvor može biti direktorijum ili ZIP sa manifest.csv/data.yaml u korenu.
    ZIP zahteva local_dataset i raspakuje se tek posle lokalnog prenosa.
    verify_source=True ponavlja sve izvorne SHA-256 provere direktorijuma.

    Kaggle privatni Dataset treba prethodno dodati notebooku kroz Add Input.
    Izvoz u /kaggle/working opstaje tek kada se sačuva verzija notebooka.
    """
    source = Path(dataset_source).expanduser().resolve()
    destination = source
    if local_dataset is not None:
        destination = Path(local_dataset).expanduser().resolve()
        if destination != source:
            destination = prepare_local_dataset(source, destination, verify_source=verify_source)
    if not (destination / 'manifest.csv').is_file() or not (destination / 'data.yaml').is_file():
        raise FileNotFoundError(f'Nedostaje pripremljeni dataset direktorijum: {destination}; ZIP zahteva local_dataset.')
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    return destination, output


def hardware_info() -> dict:
    """Čuvamo verzije i identitet računara jer vremena nisu prenosiva između GPU-ova."""
    import torch
    import psutil

    packages = {}
    for name in ('ultralytics', 'torch', 'torchvision', 'numpy', 'pandas', 'psutil'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    available = torch.cuda.is_available()
    return {'platform': detect_environment(), 'machine': platform.node(),
            'python': platform.python_version(), 'system': platform.platform(),
            'cpu': platform.processor(), 'ram_bytes': psutil.virtual_memory().total,
            'cuda_available': available, 'cuda_version': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0) if available else None,
            'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory if available else None,
            'packages': packages}
