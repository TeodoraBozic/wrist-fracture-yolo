"""Sekvencijalno izvršavanje, nastavak i prenosiva evidencija eksperimenata."""

from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from unittest.mock import patch

import pandas as pd

from .configuration import ULTRALYTICS_VERSION, configuration_id
from .environment import hardware_info
from .datasets import validate_dataset_binding


def write_json(path: Path, value: dict) -> None:
    """Zamena cele datoteke sprečava polovičan zapis pri prekidu notebooka."""
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    temporary.replace(path)


def read_registry(root: Path) -> pd.DataFrame:
    records = []
    for path in sorted(Path(root).glob('*/state.json')):
        state = json.loads(path.read_text(encoding='utf-8'))
        config = json.loads((path.parent / 'config.json').read_text(encoding='utf-8'))
        records.append(state | {'model': config['model'], 'subset': config['subset'],
                                'imgsz': config['train']['imgsz'], 'batch': config['train']['batch'],
                                'seed': config['train']['seed']})
    return pd.DataFrame(records)


def refresh_registry(root: Path) -> pd.DataFrame:
    frame = read_registry(root)
    path = Path(root) / 'experiments.csv'
    temporary = path.with_suffix('.tmp')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    return frame


def merge_registries(paths: list[Path], destination: Path) -> pd.DataFrame:
    """Spajamo platforme po identitetu; konfliktne završene rezultate ne skrivamo."""
    combined = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    completed = combined.loc[combined.status.eq('completed')]
    for identity, group in completed.groupby('id'):
        if len(group[['map50_95', 'f1', 'recall']].drop_duplicates()) > 1:
            raise ValueError(f'Konflikt rezultata za {identity}; sačuvaj odvojene replike.')
    combined['priority'] = combined.status.eq('completed').astype(int)
    combined = combined.sort_values(['priority', 'updated']).drop_duplicates('id', keep='last')
    combined = combined.drop(columns='priority')
    combined.to_csv(destination, index=False)
    return combined


def validate_backend(parameters: dict) -> None:
    """Provera radi bez učitavanja težina i bez pokretanja treninga."""
    import ultralytics
    from ultralytics.cfg import get_cfg

    if ultralytics.__version__ != ULTRALYTICS_VERSION:
        raise RuntimeError(f'Potrebna verzija ultralytics=={ULTRALYTICS_VERSION}.')
    get_cfg(overrides=parameters)


@contextmanager
def without_albumentations():
    """Isključujemo i instalirani Albumentations na Colabu/Kaggle-u.

    Ne menjamo paket na disku. Transform objekti ostaju prazni i pri
    serijalizaciji DataLoader radnicima. Jedan proces izvršava jedan trening.
    """
    from ultralytics.data.augment import Albumentations

    def initialize_disabled(self, p=1.0):
        self.p = 0.0
        self.transform = None
        self.contains_spatial = False

    with patch.object(Albumentations, '__init__', initialize_disabled):
        yield


def prepare_resume(checkpoint: Path, config: dict, dataset_yaml: Path, run_dir: Path) -> Path:
    """Čitamo isključivo sopstvene pouzdane checkpoint-e sa optimizer stanjem.

    Ultralytics pri resume čita stare apsolutne putanje iz checkpoint-a.
    Radna kopija ih prilagođava novoj platformi, original ostaje netaknut.
    """
    import torch

    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if not isinstance(saved, dict) or saved.get('epoch', -1) < 0 or saved.get('optimizer') is None:
        raise ValueError('Checkpoint nema stanje za nastavak treninga.')
    optimizer = saved['optimizer']
    if (not isinstance(optimizer, dict) or not {'state', 'param_groups'} <= optimizer.keys()
            or not isinstance(saved.get('ema'), torch.nn.Module)):
        raise ValueError('Checkpoint nema validan EMA model i optimizer stanje.')
    arguments = saved.get('train_args', {})
    for key, expected in config['train'].items():
        if arguments.get(key) != expected:
            raise ValueError(f'Checkpoint i konfiguracija se razlikuju: {key}.')
    if saved['epoch'] + 1 >= config['train']['epochs']:
        raise ValueError('Checkpoint je već dostigao planirani broj epoha.')
    saved['train_args'] = arguments | {'data': str(dataset_yaml),
                                      'project': str(run_dir.parent), 'name': run_dir.name,
                                      'save_dir': str(run_dir), 'exist_ok': True}
    relocated = run_dir / 'weights' / 'resume.pt'
    temporary = relocated.with_suffix('.tmp')
    torch.save(saved, temporary)
    temporary.replace(relocated)
    return relocated


def summarize_history(path: Path) -> dict:
    """Sve metrike uzimamo iz iste najbolje epohe, po validacionom mAP-u."""
    history = pd.read_csv(path)
    history.columns = history.columns.str.strip()
    best = history.loc[history['metrics/mAP50-95(B)'].idxmax()]
    precision, recall = float(best['metrics/precision(B)']), float(best['metrics/recall(B)'])
    result = {'precision': precision, 'recall': recall,
              'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0,
              'map50': float(best['metrics/mAP50(B)']),
              'map50_95': float(best['metrics/mAP50-95(B)']),
              'epochs_completed': int(history.epoch.max()), 'best_epoch': int(best.epoch)}
    for column in history.columns:
        if column.startswith(('train/', 'val/')):
            result[column] = float(best[column])
    if 'time' in history:
        result['history_time_seconds'] = float(history.time.max())
        result['seconds_per_epoch'] = float(history.time.max() / len(history))
    return result


class ResourceMonitor:
    """RAM uzorkujemo tokom treninga; CUDA meri sopstveni maksimum alokacije."""

    def __init__(self):
        self.peak_ram = 0
        self.stop = Event()

    def sample(self):
        import psutil

        process = psutil.Process()
        while not self.stop.is_set():
            processes = [process, *process.children(recursive=True)]
            total = 0
            for item in processes:
                try:
                    total += item.memory_info().rss
                except psutil.Error:
                    continue
            self.peak_ram = max(self.peak_ram, total)
            self.stop.wait(0.2)

    def __enter__(self):
        self.thread = Thread(target=self.sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *exception):
        self.stop.set()
        self.thread.join()


class ExperimentRunner:
    """Jedan aktivan proces po output_root; lock štiti centralni CSV i direktorijume."""

    def __init__(self, output_root: Path, datasets: dict[str, Path]):
        self.root = Path(output_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.datasets = {name: Path(path).resolve() for name, path in datasets.items()}

    def register(self, config: dict) -> Path:
        if configuration_id(config) != config['id']:
            raise ValueError('Konfiguracija je promenjena nakon izračunavanja identiteta.')
        directory = self.root / config['id']
        directory.mkdir(exist_ok=True)
        path = directory / 'config.json'
        if path.exists():
            if json.loads(path.read_text(encoding='utf-8')) != config:
                raise ValueError('Sukob konfiguracija.')
        else:
            write_json(path, config)
            self._state(directory, {'id': config['id'], 'status': 'pending'})
        return directory

    def _state(self, directory: Path, state: dict):
        state['updated'] = datetime.now(timezone.utc).isoformat()
        write_json(directory / 'state.json', state)
        refresh_registry(self.root)

    def run_group(self, configs: list[dict], *, execute=False, device=0) -> list[dict]:
        return [self.run(config, execute=execute, device=device) for config in configs]

    def run(self, config: dict, *, execute=False, device=0) -> dict:
        """Podrazumevani poziv samo registruje plan; execute=True je eksplicitan izbor."""
        lock = self.root / '.runner.lock'
        try:
            with lock.open('x', encoding='utf-8') as handle:
                handle.write(str(config['id']))
        except FileExistsError:
            raise RuntimeError('Runner je aktivan. Posle pada procesa ručno proveri i ukloni .runner.lock.')
        try:
            directory = self.register(config)
            state = json.loads((directory / 'state.json').read_text(encoding='utf-8'))
            if state['status'] == 'completed' or not execute:
                return state
            return self._execute(config, directory, state, device)
        finally:
            lock.unlink(missing_ok=True)

    def _execute(self, config, directory, state, device):
        import torch
        from ultralytics import YOLO

        validate_backend(config['train'])
        if not torch.cuda.is_available() or device not in (0, '0'):
            raise RuntimeError('Trening zahteva jedan CUDA GPU, device=0.')
        dataset_yaml = self.datasets[config['subset']]
        if not dataset_yaml.is_file():
            raise FileNotFoundError(dataset_yaml)
        validate_dataset_binding(dataset_yaml, config)
        run_dir = directory / 'train'
        checkpoint = run_dir / 'weights' / 'last.pt'
        source = config['model']
        resume = None
        if state['status'] != 'pending':
            if not checkpoint.is_file():
                raise FileNotFoundError('Prekinut pokušaj nema last.pt; pregledaj ga pre novog pokretanja.')
            resume = prepare_resume(checkpoint, config, dataset_yaml, run_dir)
            source = str(resume)
        write_json(directory / 'hardware.json', hardware_info())
        state.update(status='running', error=None)
        self._state(directory, state)
        started = perf_counter()
        torch.cuda.reset_peak_memory_stats(0)
        monitor = ResourceMonitor()
        try:
            with monitor, without_albumentations():
                model = YOLO(source)
                arguments = config['train'] | {'data': str(dataset_yaml), 'device': device,
                             'project': str(directory), 'name': 'train', 'exist_ok': True}
                if resume:
                    arguments['resume'] = str(resume)
                model.train(**arguments)
            if not (run_dir / 'weights' / 'best.pt').is_file():
                raise RuntimeError('Trening nije proizveo best.pt.')
            state.update(summarize_history(run_dir / 'results.csv'))
            from ultralytics.utils.torch_utils import get_flops, get_num_params
            state.update(parameters=get_num_params(model.model),
                         gflops=get_flops(model.model, config['train']['imgsz']),
                         model_bytes=(run_dir / 'weights' / 'best.pt').stat().st_size,
                         status='completed')
        except KeyboardInterrupt:
            state['status'] = 'interrupted'
            raise
        except Exception as error:
            state.update(status='failed', error=f'{type(error).__name__}: {error}')
            raise
        finally:
            state['training_seconds'] = state.get('training_seconds', 0) + perf_counter() - started
            state['peak_ram_bytes_sampled'] = max(state.get('peak_ram_bytes_sampled', 0), monitor.peak_ram)
            state['peak_gpu_allocated_bytes'] = max(state.get('peak_gpu_allocated_bytes', 0),
                                                    torch.cuda.max_memory_allocated(0))
            self._state(directory, state)
        return state
