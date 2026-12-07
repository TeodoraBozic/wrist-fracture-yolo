"""Ugnježđeni podskupovi pacijenata bez kopiranja slika."""

from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from wrist_fracture.data.preparation import assert_no_leakage

#sluzi za kreiranje jedinstvenog sha256 identifikatora dataseta
def dataset_identity(manifest: pd.DataFrame, dataset_root=None, *, subset_seed=42) -> str:
    """Identitet je prenosiv: apsolutne putanje platforme nisu deo potpisa."""
    columns = ['filestem', 'patient_id', 'split', 'png_sha256']
    ordered = manifest[columns].sort_values('filestem')
    # Isti manifest mora dati isti potpis i na Windows-u i na Linux-u.
    digest = sha256(ordered.to_csv(index=False, lineterminator='\n').encode())
    digest.update(f'patient-prefix-v1:seed={subset_seed}'.encode())
    if dataset_root is not None:
        for row in ordered.itertuples():
            label = Path(dataset_root) / 'labels' / row.split / f'{row.filestem}.txt'
            digest.update(row.filestem.encode())
            digest.update(sha256(label.read_bytes()).digest())
    return digest.hexdigest()

#validacija, grupisanje, balansiranje
def prepare_subsets(dataset_root: Path, destination: Path, *, seed=42,
                    counts=None) -> dict[str, Path]:
    """Pohlepno približavamo udeo pozitivnih slika i broj slika po pacijentu.

    Jedan redosled pacijenata daje strogo ugnježđene prefikse. Povezani
    duplikati ostaju zajedno; ako onemogućavaju tačne kvote, prekidamo rad.
    Izveštaj omogućava da se balans proveri pre ulaganja GPU vremena.
    """
    counts = counts or {'D25': 1066, 'D50': 2132, 'D75': 3198, 'D100': 4264}
    root, destination = Path(dataset_root).resolve(), Path(destination).resolve()
    manifest = pd.read_csv(root / 'manifest.csv', dtype={'patient_id': str})
    assert_no_leakage(manifest)
    # Zajedničke slike proveravamo jednom, a ne ponovo za svaki podskup.
    for row in manifest.itertuples():
        image = root / 'images' / row.split / f'{row.filestem}.png'
        label = root / 'labels' / row.split / f'{row.filestem}.txt'
        if not image.is_file() or not label.is_file():
            raise FileNotFoundError(f'Nedostaje slika ili anotacija: {image}')
    train = manifest.loc[manifest.split.eq('train')].copy()
    if train.patient_id.nunique() != max(counts.values()):
        raise ValueError('Broj trening pacijenata ne odgovara planiranim kvotama.')
    if any(not isinstance(count, int) or count <= 0 for count in counts.values()):
        raise ValueError('Kvote moraju biti pozitivni celi brojevi.')
    if 'leakage_group' in train and train.groupby('leakage_group').patient_id.nunique().gt(1).any():
        raise ValueError('Povezani pacijenti zahtevaju grupne kvote; pregledaj duplikate.')
    patients = train.groupby('patient_id', sort=True).agg(
        images=('filestem', 'size'), positive=('fracture_boxes', lambda values: (values > 0).sum()))
    vectors = patients[['images', 'positive']].to_numpy(dtype=float)
    target = vectors.mean(axis=0)
    remaining = list(np.random.default_rng(seed).permutation(len(patients)))
    order, current = [], np.zeros(2)
    for number in range(len(patients)):
        candidates = vectors[remaining] + current
        errors = np.square((candidates - (number + 1) * target) / np.maximum(target, 1)).sum(axis=1)
        selected = remaining.pop(int(np.argmin(errors)))
        order.append(patients.index[selected])
        current += vectors[selected]
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'patient_id': order, 'order': range(1, len(order) + 1)}).to_csv(
        destination / 'patient_order.csv', index=False)
    identity = dataset_identity(manifest, root, subset_seed=seed)
    configs, report = {}, []
    for name, count in counts.items():
        selected = train.loc[train.patient_id.isin(order[:count])]
        config = {'path': root.as_posix(), 'names': {0: 'fracture'}, 'nc': 1}
        for split in ('train', 'val', 'test'):
            rows = selected if split == 'train' else manifest.loc[manifest.split.eq(split)]
            paths = [root / 'images' / split / f'{stem}.png' for stem in rows.filestem]
            listing = destination / f'{name}_{split}.txt'
            listing.write_text('\n'.join(path.as_posix() for path in paths) + '\n', encoding='utf-8')
            config[split] = listing.as_posix()
        configs[name] = destination / f'{name}.yaml'
        configs[name].write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
        metadata = {'dataset_id': identity, 'subset': name, 'seed': seed,
                    'list_hashes': {split: sha256(Path(config[split]).read_bytes()).hexdigest()
                                    for split in ('train', 'val', 'test')}}
        configs[name].with_suffix('.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
        report.append({'subset': name, 'patients': count, 'images': len(selected),
                       'positive_fraction': float(selected.fracture_boxes.gt(0).mean()),
                       'dataset_id': identity, 'seed': seed})
    pd.DataFrame(report).to_csv(destination / 'subset_report.csv', index=False)
    return configs


def validate_dataset_binding(dataset_yaml: Path, config: dict) -> None:
    """Sprečava da tačan ID eksperimenta slučajno dobije pogrešne liste ili anotacije."""
    path = Path(dataset_yaml)
    metadata = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
    data = yaml.safe_load(path.read_text(encoding='utf-8'))
    if metadata['dataset_id'] != config['dataset_id'] or metadata['subset'] != config['subset']:
        raise ValueError('Dataset ne odgovara identitetu eksperimenta.')
    for split, expected in metadata['list_hashes'].items():
        if sha256(Path(data[split]).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Lista {split} je promenjena; ponovo pripremi plan.')
    root = Path(data['path'])
    manifest = pd.read_csv(root / 'manifest.csv', dtype={'patient_id': str})
    if dataset_identity(manifest, root, subset_seed=metadata['seed']) != config['dataset_id']:
        raise ValueError('Manifest ili anotacije su promenjeni posle pripreme plana.')
