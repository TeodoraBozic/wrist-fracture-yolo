"""Plan eksperimenata i izbor kandidata isključivo na validacionim rezultatima."""

from copy import deepcopy
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import pandas as pd
import yaml

ULTRALYTICS_VERSION = '8.3.221'


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding='utf-8'))


def configuration_id(config: dict) -> str:
    """Grupa i lokacija nisu naučni parametri; identične probe dele identitet."""
    scientific = {key: config[key] for key in ('model', 'subset', 'dataset_id', 'train')}
    scientific['ultralytics'] = ULTRALYTICS_VERSION
    scientific['albumentations'] = False
    return sha256(json.dumps(scientific, sort_keys=True, allow_nan=False).encode()).hexdigest()


def experiment(model: str, subset: str, dataset_id: str, training: dict, **overrides) -> dict:
    parameters = deepcopy(training)
    parameters.update(overrides)
    if model not in ('yolo11s.pt', 'yolo11m.pt', 'yolo11l.pt'):
        raise ValueError('Očekuju se COCO YOLO11-S/M/L težine.')
    if parameters['batch'] not in (8, 16, 32):
        raise ValueError('Izaberi zajednički batch 8, 16 ili 32.')
    if not parameters['pretrained'] or not parameters['val']:
        raise ValueError('Pretrained težine i validacija su obavezni.')
    config = {'model': model, 'subset': subset, 'dataset_id': dataset_id, 'train': parameters}
    config['id'] = configuration_id(config)
    return config


def initial_plan(config_root: Path, dataset_id: str, *, batch=None) -> dict[str, list[dict]]:
    """A i C dele referentnu rezoluciju 640; C sadrži samo nove treninge."""
    root = Path(config_root)
    training = load_yaml(root / 'training.yaml') | load_yaml(root / 'no_augmentation.yaml')
    if batch is not None:
        training['batch'] = batch
    search = load_yaml(root / 'search.yaml')
    plan = {'A': [], 'B': [], 'C': []}
    for model in search['models']:
        plan['A'].append(experiment(model, 'D100', dataset_id, training))
        for subset in ('D25', 'D50', 'D75'):
            plan['B'].append(experiment(model, subset, dataset_id, training))
        for resolution in search['resolutions']:
            if resolution != 640:
                plan['C'].append(experiment(model, 'D100', dataset_id, training, imgsz=resolution))
    return plan


def select_best(candidates: list[dict], registry: pd.DataFrame) -> dict:
   #svi kandidati zavrseni moraju da budu i map je kriterijum a poslee toga recall i f1
    if not candidates:
        raise ValueError('Nema kandidata.')
    if registry.empty or 'id' not in registry:
        raise ValueError('Pre izbora završi sve kandidate.')
    rows = registry.set_index('id')
    ids = list(dict.fromkeys(config['id'] for config in candidates))
    if any(identity not in rows.index or rows.loc[identity, 'status'] != 'completed' for identity in ids):
        raise ValueError('Pre izbora završi sve kandidate.')
    scores = rows.loc[ids, ['map50_95', 'f1', 'recall']].apply(pd.to_numeric, errors='raise')
    if scores.isna().any().any():
        raise ValueError('Nedostaju validacione metrike.')
    winner = scores.sort_values(['map50_95', 'f1', 'recall'], ascending=False, kind='stable').index[0]
    return deepcopy(next(config for config in candidates if config['id'] == winner))


def search_stage(stage: str, previous_best: dict, search: dict) -> list[dict]:
    """Najbolji prethodni kandidat postaje osnova sledećeg koraka D."""
    if previous_best['model'] != 'yolo11m.pt' or previous_best['subset'] != 'D100':
        raise ValueError('D1–D4 koriste YOLO11-M i D100.')
    if stage == 'D1':
        changes = [{'optimizer': optimizer, 'lr0': rate}
                   for optimizer, rates in search[stage].items() for rate in rates]
    else:
        if stage not in ('D2', 'D3', 'D4'):
            raise ValueError(stage)
        keys = list(search[stage])
        changes = [dict(zip(keys, values)) for values in product(*(search[stage][key] for key in keys))]
    return [experiment(previous_best['model'], 'D100', previous_best['dataset_id'],
                       previous_best['train'], **change) for change in changes]


def transfer(best: dict) -> list[dict]:
    """D5 proverava prenos; svaki model ponovo kreće od COCO težina."""
    return [experiment(model, 'D100', best['dataset_id'], best['train'])
            for model in ('yolo11s.pt', 'yolo11l.pt')]


def augmentation_pairs(best_by_model: list[dict], search: dict) -> list[dict]:
    """Kontrola bez augmentacije i njen par imaju sve ostale iste parametre."""
    return [candidate for best in best_by_model for candidate in
            (deepcopy(best), experiment(best['model'], best['subset'], best['dataset_id'],
                                       best['train'], **search['augmentation']))]


def optional_repetitions(configs: list[dict], *, seeds=(123, 2026), rect=False) -> list[dict]:
    return [experiment(config['model'], config['subset'], config['dataset_id'], config['train'],
                       seed=seed, rect=rect) for config in configs for seed in seeds]
