"""Putanje i podaci o računaru nezavisni od platforme."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import shutil

#prepoznaje gde se projekat izvršava na osnovu sistemskih promenljivih i karakterističnih direktorijuma
#posto imam 2 opcije kaggle i colab mora da trening bude nezavisan od ta 2 konkretno
def detect_environment() -> str:
    if os.environ.get('COLAB_RELEASE_TAG') or Path('/content').is_dir():
        return 'colab'
    if os.environ.get('KAGGLE_KERNEL_RUN_TYPE') or Path('/kaggle/input').is_dir():
        return 'kaggle'
    return 'local'


def prepare_paths(dataset_source: Path, output_root: Path, *, local_dataset=None) -> tuple[Path, Path]:
    """Kopiranje sa Drive-a je eksplicitno; izvorni dataset se nikada ne menja.

    Kaggle privatni Dataset treba prethodno dodati notebooku kroz Add Input.
    Izvoz u /kaggle/working opstaje tek kada se sačuva verzija notebooka.
    """
    source = Path(dataset_source).expanduser().resolve()
    if not (source / 'manifest.csv').is_file() or not (source / 'data.yaml').is_file():
        raise FileNotFoundError(f'Nedostaje pripremljeni dataset: {source}')
    destination = source
    if local_dataset is not None:
        destination = Path(local_dataset).expanduser().resolve()
        if destination != source:
            if source in destination.parents or destination in source.parents:
                raise ValueError('Izvor i lokalna kopija ne smeju biti ugnježđeni.')
            if destination.exists():
                raise FileExistsError('Koristi novu lokalnu putanju da izbegneš mešanje verzija.')
            shutil.copytree(source, destination)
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
