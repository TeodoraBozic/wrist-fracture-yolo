"""Auditable, patient-separated single-class YOLO preparation; originals are read-only."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import shutil
from threading import local

import numpy as np
import pandas as pd
from PIL import Image
import yaml

from .eda import AnnotationAudit, validate_yolo_row
from .eda_cache import signature
from .image_eda import INDEX_COLUMNS, ImageStore

SPLITS = ('train', 'val', 'test')
COORDINATES = ['cx', 'cy', 'width', 'height']
ISSUE_COLUMNS = ['filestem', 'member', 'line', 'issue', 'action']
POLICY = {'schema': 1, 'conversion': 'round(uint16 / 257)', 'class_id': 0,
          'class_name': 'fracture', 'resize': False, 'augmentation': False}


def clean_annotations(audit: AnnotationAudit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep fracture only, reject invalid geometry and remove exact duplicate boxes.

    Tiny export rounding excursions (<=1e-6) are clipped at continuous image
    edges and logged. Larger violations are removed, never silently clipped.
    Parser issues remain in the report, including rows which could not be parsed.
    """
    issues = [{**{k: row[k] for k in ('filestem', 'member', 'line')},
               'issue': row['issue'], 'action': 'source_issue'}
              for row in audit.issues.to_dict('records')]
    records = []
    for row in audit.boxes.sort_values(['filestem', 'member', 'line']).to_dict('records'):
        if row['class_name'] != 'fracture':
            continue
        identity = {k: row[k] for k in ('filestem', 'member', 'line')}
        errors = validate_yolo_row(['0', *(str(row[k]) for k in COORDINATES)], 1)
        if errors or not row['valid']:
            issues.append({**identity, 'issue': ','.join(errors) or 'invalid_source_row',
                           'action': 'removed_invalid'})
            continue
        cx, cy, w, h = (float(row[k]) for k in COORDINATES)
        edges = np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])
        clipped = edges.clip(0, 1)
        if not np.array_equal(edges, clipped):
            x0, y0, x1, y1 = clipped
            cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            issues.append({**identity, 'issue': 'export_rounding_at_edge',
                           'action': 'corrected_within_1e-6'})
        records.append({**row, 'class_id': 0, 'class_name': 'fracture',
                        'cx': cx, 'cy': cy, 'width': w, 'height': h, 'area': w * h})
    cleaned = pd.DataFrame(records, columns=audit.boxes.columns)
    duplicated = cleaned.duplicated(['filestem', *COORDINATES])
    for row in cleaned.loc[duplicated].to_dict('records'):
        issues.append({**{k: row[k] for k in ('filestem', 'member', 'line')},
                       'issue': 'duplicate_fracture_box', 'action': 'removed_duplicate'})
    return (cleaned.loc[~duplicated].reset_index(drop=True),
            pd.DataFrame(issues, columns=ISSUE_COLUMNS))


def preparation_inventory(metadata, audit, index, index_issues, boxes):
    """Require complete one-to-one linkage; never turn missing labels into negatives.

    Unresolved parser errors block publication. Cleaned rows and the issue report
    remain available for review; no image is silently omitted.
    """
    if not index_issues.empty or index.empty:
        raise ValueError('Nepotpun ili nečitljiv inventar slika.')
    for frame, name in [(metadata, 'CSV'), (audit.files, 'anotacije'), (index, 'slike')]:
        stems = frame.filestem
        if stems.isna().any() or stems.duplicated().any() or not stems.map(
                lambda s: bool(re.fullmatch(r'[A-Za-z0-9_-]+', str(s)))).all():
            raise ValueError(f'Nejednoznačni ili nebezbedni identifikatori: {name}.')
    if not set(metadata.filestem) == set(index.filestem) == set(audit.files.filestem):
        raise ValueError('CSV, slike i anotacije ne pokrivaju isti kompletan skup.')
    if not audit.files.parse_ok.all():
        raise ValueError('Nevalidne izvorne anotacije zahtevaju pregled pre objavljivanja dataseta.')
    if metadata.patient_id.isna().any() or metadata.patient_id.astype(str).str.strip().eq('').any():
        raise ValueError('Nedostaje identitet pacijenta; bezbedna podela nije moguća.')
    images = index.merge(metadata[['filestem', 'patient_id', 'projection', 'age']],
                         on='filestem', validate='one_to_one')
    counts = boxes.groupby('filestem').size()
    images['fracture_boxes'] = images.filestem.map(counts).fillna(0).astype(int)
    images['has_fracture'] = images.fracture_boxes.gt(0)
    return images.sort_values('filestem').reset_index(drop=True)


def identical_source_links(images):
    """Verify ZIP CRC/size candidates with SHA-256; connect exact encoded duplicates.

    CRC is only a candidate filter, never proof of duplicate content. Final
    validation additionally checks all decoded converted pixel hashes.
    """
    candidates = images.loc[images.crc.notna() & images.duplicated(['bytes', 'crc'], keep=False)]
    records = []
    with ImageStore() as store:
        for row in candidates.to_dict('records'):
            records.append({'filestem': row['filestem'], 'patient_id': row['patient_id'],
                            'source_sha256': store.byte_hash(row)})
    result = pd.DataFrame(records, columns=['filestem', 'patient_id', 'source_sha256'])
    return result.loc[result.source_sha256.duplicated(keep=False)].reset_index(drop=True)


def patient_split(images, *, seed=42, ratios=(.70, .15, .15), duplicate_links=None):
    """Greedy multistart grouping balances image counts AND positive/negative counts.

    Whole patients (and any linked duplicate patients) are indivisible. Largest
    remainder quotas target patient counts. Eight seeded starts and 8,000 swap
    proposals per start minimize normalized squared errors for total images,
    positive images, negative images and patients. No image is sampled away.
    """
    ratios = np.asarray(ratios, dtype=float)
    if len(ratios) != 3 or (ratios <= 0).any() or not np.isclose(ratios.sum(), 1):
        raise ValueError('Očekivana su tri pozitivna udela sa zbirom 1.')
    if images.empty or images.filestem.duplicated().any() or images.patient_id.isna().any():
        raise ValueError('Za podelu su potrebne jedinstvene slike i poznati pacijenti.')
    patients = sorted(images.patient_id.astype(str).unique())
    if len(patients) < 3:
        raise ValueError('Za tri skupa potrebna su najmanje tri pacijenta.')
    parent = {p: p for p in patients}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]
            p = parent[p]
        return p

    if duplicate_links is not None and not duplicate_links.empty:
        for _, group in duplicate_links.groupby('source_sha256', sort=True):
            ids = sorted(group.patient_id.astype(str).unique())
            for p in ids[1:]:
                a, b = find(ids[0]), find(p)
                parent[max(a, b)] = min(a, b)
    frame = images.assign(patient_id=images.patient_id.astype(str))
    frame['leakage_group'] = frame.patient_id.map(lambda p: find(p))
    grouped = frame.groupby('leakage_group', sort=True).agg(
        total=('filestem', 'size'), positive=('has_fracture', 'sum'),
        patients=('patient_id', 'nunique'))
    if len(grouped) < 3:
        raise ValueError('Duplikati povezuju pacijente u manje od tri nezavisne grupe.')
    vectors = grouped[['total', 'positive']].to_numpy(dtype=float)
    vectors = np.column_stack([vectors, vectors[:, 0] - vectors[:, 1], grouped.patients])
    targets = ratios[:, None] * vectors.sum(axis=0)
    denominators = np.maximum(targets, 1)
    quotas = np.floor(ratios * len(patients)).astype(int)
    for i in np.argsort(-(ratios * len(patients) - quotas), kind='stable')[:len(patients) - quotas.sum()]:
        quotas[i] += 1
    rng = np.random.default_rng(seed)
    best = None

    def score(counts):
        return float(np.square((counts - targets) / denominators).sum())

    for _ in range(8):
        order = np.argsort(-(vectors[:, 0] * rng.uniform(.85, 1.15, len(vectors))), kind='stable')
        counts = np.zeros((3, 4))
        assignment = np.zeros(len(vectors), dtype=int)
        for g in order:
            allowed = np.flatnonzero(counts[:, 3] + vectors[g, 3] <= quotas)
            if not len(allowed):
                allowed = np.arange(3)
            costs = []
            for s in allowed:
                candidate = counts.copy()
                candidate[s] += vectors[g]
                costs.append(score(candidate))
            s = allowed[int(np.argmin(costs))]
            assignment[g] = s
            counts[s] += vectors[g]
        current_score = score(counts)
        for _ in range(8000):
            a, b = rng.integers(0, len(vectors), size=2)
            sa, sb = assignment[a], assignment[b]
            if sa == sb or vectors[a, 3] != vectors[b, 3]:
                continue
            candidate = counts.copy()
            delta = vectors[b] - vectors[a]
            candidate[sa] += delta
            candidate[sb] -= delta
            cost = score(candidate)
            if cost < current_score:
                counts, current_score = candidate, cost
                assignment[a], assignment[b] = sb, sa
        if best is None or current_score < best[0]:
            best = (current_score, assignment.copy())
    mapping = dict(zip(grouped.index, [SPLITS[s] for s in best[1]]))
    frame['split'] = frame.leakage_group.map(mapping)
    assert_no_leakage(frame)
    return frame.sort_values('filestem').reset_index(drop=True)


def assert_no_leakage(manifest):
    if (manifest.patient_id.isna().any() or not manifest.filestem.map(
            lambda s: bool(re.fullmatch(r'[A-Za-z0-9_-]+', str(s)))).all()):
        raise ValueError('Nedostaju identifikatori pacijenata ili nazivi slika nisu bezbedni.')
    if manifest.filestem.duplicated().any() or not manifest.split.isin(SPLITS).all():
        raise ValueError('Slika nije jednoznačno dodeljena jednom skupu.')
    for key in ('patient_id', 'leakage_group', 'source_pixel_sha256', 'pixel_sha256'):
        if key in manifest and manifest.groupby(key).split.nunique().gt(1).any():
            raise ValueError(f'Data leakage: {key} se pojavljuje u više skupova.')
    if set(manifest.split) != set(SPLITS):
        raise ValueError('Jedan od skupova je prazan.')


def split_statistics(manifest):
    result = manifest.groupby('split').agg(
        images=('filestem', 'size'), patients=('patient_id', 'nunique'),
        positive=('has_fracture', 'sum'), boxes=('fracture_boxes', 'sum')).reindex(SPLITS)
    result['negative'] = result.images - result.positive
    result['image_fraction'] = result.images / len(manifest)
    result['positive_fraction'] = result.positive / result.images
    return result


def to_uint8(array):
    """Fixed full-range quantization, no clipping, windowing or geometric changes.

    The inverse approximation uint8*257 has an absolute error <=128 DN.
    uint32 arithmetic avoids overflow. No per-image or population fitting.
    """
    if array.ndim != 2 or array.dtype.kind != 'u' or array.dtype.itemsize != 2:
        raise ValueError('Konverzija zahteva originalni unsigned 16-bitni jednokanalni raster.')
    return ((array.astype(np.uint32) + 128) // 257).astype(np.uint8)


def _atomic_bytes(path, content):
    temporary = path.with_name(path.name + '.part')
    try:
        temporary.write_bytes(content)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _pixel_hash(array):
    return sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def label_text(boxes):
    # 17 significant digits round-trip float64 coordinates without shrinking boxes.
    return ''.join('0 ' + ' '.join(format(float(row[k]), '.17g') for k in COORDINATES) + '\n'
                   for row in boxes.to_dict('records'))


def export_yolo(manifest, boxes, destination, *, source_fingerprints, seed=42, progress=None, workers=4):
    """Materialize atomically per image; resume only checksum-verified outputs.

    A recipe lock prevents concurrent writers. Existing unrelated output or a
    different recipe is refused. Failed runs retain checkpoints and no data.yaml;
    the configuration is published only after independent full validation.
    """
    if not isinstance(workers, int) or workers < 1:
        raise ValueError('Broj radnih niti mora biti pozitivan ceo broj.')
    destination = Path(destination).resolve()
    for source in manifest.source.unique():
        source = Path(source).resolve()
        if destination == source or destination in source.parents or source in destination.parents:
            raise ValueError('Odredište mora biti odvojeno od originalnih izvora.')
    assert_no_leakage(manifest)
    recipe = {**POLICY, 'seed': seed, 'ratios': [.7, .15, .15],
              'sources': source_fingerprints,
              'input_index': signature(manifest[INDEX_COLUMNS].to_dict('records')),
              'split': signature(manifest[['filestem', 'patient_id', 'split']].to_dict('records')),
              'boxes': signature(boxes[['filestem', *COORDINATES]].to_dict('records')),
              'implementation': sha256(Path(__file__).read_bytes()).hexdigest(),
              'numpy': np.__version__, 'pillow': Image.__version__, 'pandas': pd.__version__}
    recipe['signature'] = signature(recipe)
    recipe_path = destination / 'preparation.json'
    if destination.exists() and any(destination.iterdir()):
        if not recipe_path.is_file() or json.loads(recipe_path.read_text('utf-8')) != recipe:
            raise ValueError('Odredište sadrži drugi recept ili tuđe datoteke; koristite novo odredište.')
    destination.mkdir(parents=True, exist_ok=True)
    lock = destination / '.preparation.lock'
    try:
        handle = lock.open('x')
    except FileExistsError as error:
        raise RuntimeError('Priprema je već pokrenuta; proverite zaključavanje odredišta.') from error
    handle.close()
    try:
        _atomic_bytes(recipe_path, json.dumps(recipe, indent=2, ensure_ascii=False).encode())
        (destination / 'data.yaml').unlink(missing_ok=True)
        for split in SPLITS:
            for kind in ('images', 'labels'):
                (destination / kind / split).mkdir(parents=True, exist_ok=True)
        checkpoint_dir = destination / '.checkpoints'
        checkpoint_dir.mkdir(exist_ok=True)
        by_image = {stem: group for stem, group in boxes.groupby('filestem')}
        stores = []
        thread_state = local()

        def initialize_worker():
            thread_state.store = ImageStore().__enter__()
            stores.append(thread_state.store)

        def prepare_row(row):
            store = thread_state.store
            stem, split = row['filestem'], row['split']
            image_path = destination / 'images' / split / f'{stem}.png'
            label_path = destination / 'labels' / split / f'{stem}.txt'
            expected_label = label_text(by_image.get(stem, boxes.iloc[:0])).encode()
            checkpoint = checkpoint_dir / f'{stem}.json'
            record = None
            try:
                prior = json.loads(checkpoint.read_text('utf-8'))
                if (prior['signature'] == recipe['signature']
                        and sha256(image_path.read_bytes()).hexdigest() == prior['png_sha256']
                        and label_path.read_bytes() == expected_label):
                    record = prior
            except (OSError, ValueError, KeyError, TypeError):
                pass
            if record is None:
                if shutil.disk_usage(destination).free < 100 * 1024**2:
                    raise OSError('Manje od 100 MiB slobodnog prostora; obrada je bezbedno zaustavljena.')
                array, info = store.decode(row)
                if (info['format'] != 'PNG' or info['stored_bits'] != 16
                        or info['frames'] != 1 or not info['unsigned_source']):
                    raise ValueError(f'Nepodržan izvorni format: {stem}.')
                # Pillow may represent unsigned 16-bit PNG as int32 in old versions.
                if array.dtype.kind == 'i' and array.min() >= 0 and array.max() <= 65535:
                    array = array.astype(np.uint16)
                converted = to_uint8(array)
                temporary = image_path.with_name(image_path.name + '.part')
                try:
                    Image.fromarray(converted).save(temporary, format='PNG', compress_level=6)
                    temporary.replace(image_path)
                finally:
                    temporary.unlink(missing_ok=True)
                _atomic_bytes(label_path, expected_label)
                error = np.abs(array.astype(np.int32) - converted.astype(np.int32) * 257)
                record = {'signature': recipe['signature'], 'filestem': stem,
                          'width_px': info['width_px'], 'height_px': info['height_px'],
                          'png_sha256': sha256(image_path.read_bytes()).hexdigest(),
                          'pixel_sha256': _pixel_hash(converted),
                          'source_pixel_sha256': _pixel_hash(array),
                          'max_error_dn': int(error.max()), 'mean_error_dn': float(error.mean())}
                _atomic_bytes(checkpoint, json.dumps(record).encode())
            return record

        rows = manifest.sort_values('filestem').to_dict('records')
        outputs = []
        pool = ThreadPoolExecutor(max_workers=workers, initializer=initialize_worker)
        try:
            # Bound submitted work to 32 images, including during cancellation.
            for start in range(0, len(rows), 32):
                for record in pool.map(prepare_row, rows[start:start + 32]):
                    outputs.append(record)
                    number = len(outputs)
                    if progress is not None and (number % 1000 == 0 or number == len(rows)):
                        progress(number, len(rows))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
            for store in stores:
                store.__exit__(None, None, None)
        output = pd.DataFrame(outputs).drop(columns='signature')
        result = manifest.merge(output, on='filestem', validate='one_to_one')
        assert_no_leakage(result)
        report = validate_dataset(destination, result, boxes)
        _atomic_bytes(destination / 'manifest.csv', result.to_csv(index=False).encode('utf-8'))
        _atomic_bytes(destination / 'validation.json', json.dumps(report, indent=2).encode())
        config = {'path': destination.as_posix(), 'train': 'images/train',
                  'val': 'images/val', 'test': 'images/test', 'nc': 1, 'names': {0: 'fracture'}}
        _atomic_bytes(destination / 'data.yaml', yaml.safe_dump(config, sort_keys=False).encode())
        return result, report
    finally:
        lock.unlink(missing_ok=True)


def validate_dataset(destination, manifest, boxes):
    """Read every exported PNG and TXT; reject extras, corruption and label drift."""
    destination = Path(destination)
    assert_no_leakage(manifest)
    if manifest.max_error_dn.gt(128).any():
        raise ValueError('Prekoračena je greška kvantizacije.')
    expected_images, expected_labels = set(), set()
    by_image = {stem: group for stem, group in boxes.groupby('filestem')}
    count = 0
    for row in manifest.to_dict('records'):
        stem, split = row['filestem'], row['split']
        png = destination / 'images' / split / f'{stem}.png'
        txt = destination / 'labels' / split / f'{stem}.txt'
        expected_images.add(png.resolve())
        expected_labels.add(txt.resolve())
        with Image.open(png) as image:
            image.load()
            pixels = np.array(image)
            if (image.format != 'PNG' or image.mode != 'L' or pixels.dtype != np.uint8
                    or image.size != (row['width_px'], row['height_px'])):
                raise ValueError(f'Pogrešan format ili dimenzije: {stem}.')
        if (sha256(png.read_bytes()).hexdigest() != row['png_sha256']
                or _pixel_hash(pixels) != row['pixel_sha256']):
            raise ValueError(f'Promenjen sadržaj slike: {stem}.')
        text = txt.read_text('utf-8')
        if text != label_text(by_image.get(stem, boxes.iloc[:0])):
            raise ValueError(f'Anotacije odstupaju od očišćenog izvora: {stem}.')
        seen = set()
        for line in text.splitlines():
            fields = line.split()
            if fields[0] != '0' or validate_yolo_row(fields, 1):
                raise ValueError(f'Nevalidan YOLO red: {stem}.')
            coordinates = tuple(map(float, fields[1:]))
            if coordinates in seen:
                raise ValueError(f'Dupliran YOLO red: {stem}.')
            seen.add(coordinates)
            count += 1
        if len(seen) != row['fracture_boxes']:
            raise ValueError(f'Broj okvira nije usklađen: {stem}.')
    actual_images = {p.resolve() for p in (destination / 'images').rglob('*') if p.is_file()}
    actual_labels = {p.resolve() for p in (destination / 'labels').rglob('*') if p.is_file()}
    if actual_images != expected_images or actual_labels != expected_labels:
        raise ValueError('Nedostajuće ili dodatne datoteke u konačnom datasetu.')
    if count != len(boxes):
        raise ValueError('Nisu sačuvani svi očišćeni okviri.')
    overlaps = {f'{a}/{b}': len(set(manifest.loc[manifest.split.eq(a), 'patient_id']) &
                               set(manifest.loc[manifest.split.eq(b), 'patient_id']))
                for a, b in combinations(SPLITS, 2)}
    return {'valid': True, 'images': len(manifest), 'labels': len(manifest),
            'boxes': count, 'negative_images': int((~manifest.has_fracture).sum()),
            'patient_overlap': overlaps, 'cross_split_pixel_duplicates': 0,
            'max_quantization_error_dn': int(manifest.max_error_dn.max())}
