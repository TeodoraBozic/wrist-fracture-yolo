"""Završna evaluacija i analiza detekcija uz jasno definisan protokol."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .configuration import load_yaml
from .datasets import validate_dataset_binding
from .environment import hardware_info
from .runner import ResourceMonitor, write_json


def freeze_selection(configs: list[dict], destination: Path, rationale: str) -> None:
    """Odluke zaključavamo pre prvog pristupa test skupu; zapis se ne prepisuje."""
    if not rationale.strip() or not configs:
        raise ValueError('Navedi finaliste i obrazloženje na osnovu validacije.')
    with Path(destination).open('x', encoding='utf-8') as handle:
        json.dump({'ids': [config['id'] for config in configs], 'rationale': rationale,
                   'configs': configs}, handle, ensure_ascii=False, indent=2)


def evaluate(config: dict, run_root: Path, dataset_yaml: Path, *, split='val',
             selection_file=None, device=0) -> dict:
    """Ultralytics čuva standardne PR krive, confusion matrix i predikcije."""
    from ultralytics import YOLO
    from .runner import validate_backend

    validate_backend(config['train'])
    validate_dataset_binding(dataset_yaml, config)
    if split not in ('val', 'test'):
        raise ValueError('Dozvoljeni su val i test.')
    if split == 'test':
        if selection_file is None:
            raise ValueError('Pre test evaluacije zaključaj finalne konfiguracije.')
        selection = json.loads(Path(selection_file).read_text(encoding='utf-8'))
        if config not in selection['configs']:
            raise ValueError('Konfiguracija nije među zaključanim finalistima.')
    directory = Path(run_root) / config['id']
    checkpoint = directory / 'train' / 'weights' / 'best.pt'
    model = YOLO(checkpoint)
    metrics = model.val(data=str(dataset_yaml), split=split, imgsz=config['train']['imgsz'],
                        batch=config['train']['batch'], device=device, conf=0.001, iou=0.7,
                        max_det=300, half=False, augment=False, plots=True, save_json=True,
                        project=str(directory), name=f'evaluation_{split}', exist_ok=True)
    precision, recall = float(metrics.box.mp), float(metrics.box.mr)
    summary = {'split': split, 'precision': precision, 'recall': recall,
               'f1': 2 * precision * recall / (precision + recall) if precision + recall else 0,
               'map50': float(metrics.box.map50), 'map50_95': float(metrics.box.map),
               'speed_ms': metrics.speed, 'hardware': hardware_info()}
    write_json(directory / f'evaluation_{split}.json', summary)
    return summary


def collect_detections(checkpoint: Path, dataset_yaml: Path, manifest: pd.DataFrame, *,
                       split='val', imgsz=640, device=0, selection_file=None,
                       experiment_id=None) -> list[dict]:
    """Čuvamo normalizovane koordinate; negativne slike ulaze u imenilac FROC-a."""
    from ultralytics import YOLO

    if split not in ('val', 'test'):
        raise ValueError(split)
    if split == 'test':
        if selection_file is None or experiment_id is None:
            raise ValueError('Test analiza zahteva zaključan izbor.')
        selection = json.loads(Path(selection_file).read_text(encoding='utf-8'))
        if experiment_id not in selection['ids']:
            raise ValueError('Model nije finalista.')
        expected = Path(selection_file).parent / experiment_id / 'train' / 'weights' / 'best.pt'
        if Path(checkpoint).resolve() != expected.resolve():
            raise ValueError('Checkpoint nije iz zaključanog eksperimenta.')
    data = load_yaml(dataset_yaml)
    listing = Path(data[split])
    if not listing.is_file():
        raise FileNotFoundError(listing)
    root = Path(data['path'])
    metadata = manifest.set_index('filestem')
    model = YOLO(checkpoint)
    records = []
    # TXT izvor omogućava učitavanje po jedne slike umesto celog skupa u RAM.
    predictions = model.predict(source=str(listing), batch=1, imgsz=imgsz, device=device, conf=0.001,
                                iou=0.7, max_det=300, half=False, augment=False,
                                stream=True, verbose=False)
    for prediction in predictions:
        image = Path(prediction.path)
        rows = []
        for line in (root / 'labels' / split / f'{image.stem}.txt').read_text().splitlines():
            class_id, center_x, center_y, width, height = map(float, line.split())
            if class_id != 0:
                raise ValueError('Očekuje se jedna klasa fracture.')
            rows.append([center_x - width / 2, center_y - height / 2,
                         center_x + width / 2, center_y + height / 2])
        records.append({'image': str(image), 'filestem': image.stem,
                        'projection': str(metadata.loc[image.stem, 'projection']),
                        'truth': rows, 'boxes': prediction.boxes.xyxyn.cpu().tolist(),
                        'scores': prediction.boxes.conf.cpu().tolist()})
    return records


def match_detections(records: list[dict], *, confidence=0.25, iou_threshold=0.5) -> pd.DataFrame:
    """Jedan prelom može dati najviše jedan TP; duplirane detekcije postaju FP.

    Uparivanje se radi po opadajućoj pouzdanosti. IoU preuzimamo iz biblioteke.
    FROC je analiza lezija pri IoU=0.5, a ne zamena za Ultralytics mAP.
    """
    import torch
    from ultralytics.utils.metrics import box_iou

    rows = []
    for record in records:
        truth = torch.tensor(record['truth'], dtype=torch.float32).reshape(-1, 4)
        boxes = torch.tensor(record['boxes'], dtype=torch.float32).reshape(-1, 4)
        overlaps = box_iou(boxes, truth).numpy()
        matched = set()
        for index in np.argsort(-np.asarray(record['scores']), kind='stable'):
            score = record['scores'][index]
            if score < confidence:
                continue
            available = [target for target in range(len(truth)) if target not in matched]
            target = max(available, key=lambda target: overlaps[index, target]) if available else None
            correct = target is not None and overlaps[index, target] >= iou_threshold
            if correct:
                matched.add(target)
            reference = truth[target].tolist() if correct else boxes[index].tolist()
            area = (reference[2] - reference[0]) * (reference[3] - reference[1])
            rows.append({'image': record['image'], 'projection': record['projection'],
                         'kind': 'TP' if correct else 'FP', 'score': score, 'area': area,
                         'box': boxes[index].tolist()})
        for target, box in enumerate(truth.tolist()):
            if target not in matched:
                rows.append({'image': record['image'], 'projection': record['projection'],
                             'kind': 'FN', 'score': None,
                             'area': (box[2] - box[0]) * (box[3] - box[1]), 'box': box})
    return pd.DataFrame(rows, columns=['image', 'projection', 'kind', 'score', 'area', 'box'])


def froc_curve(records: list[dict], *, thresholds=None, iou_threshold=0.5) -> pd.DataFrame:
    """Osetljivost po leziji naspram FP/slika, uključujući slike bez preloma.

    Kriva je ograničena početnim conf=0.001 i max_det=300 iz predikcije.
    """
    thresholds = np.linspace(0.001, 1, 101) if thresholds is None else thresholds
    lesions = sum(len(record['truth']) for record in records)
    rows = []
    for threshold in thresholds:
        matches = match_detections(records, confidence=threshold, iou_threshold=iou_threshold)
        rows.append({'confidence': threshold,
                     'sensitivity': float(matches.kind.eq('TP').sum() / lesions) if lesions else np.nan,
                     'fp_per_image': float(matches.kind.eq('FP').sum() / len(records)) if records else np.nan})
    return pd.DataFrame(rows)


def stratified_summary(matches: pd.DataFrame, *, projection_mapping=None) -> dict[str, pd.DataFrame]:
    """Veličina je udeo površine originalne slike; pragovi nisu COCO piksel pragovi.

    Za AP/LAT je potrebna potvrđena mapa iz dokumentacije dataseta. Iz kodova
    projekcije se ne nagađa orijentacija. Za FP veličina pripada predikciji.
    """
    frame = matches.copy()
    frame['size'] = pd.cut(frame.area, [0, .01, .05, float('inf')],
                           labels=['small', 'medium', 'large'], include_lowest=True)
    results = {}
    columns = ['size']
    if projection_mapping is not None:
        frame['view'] = frame.projection.map(projection_mapping)
        if frame.view.isna().any():
            raise ValueError('Mapa projekcija ne pokriva pouzdano sve slike.')
        columns.append('view')
    for column in columns:
        table = pd.crosstab(frame[column], frame.kind).reindex(columns=['TP', 'FP', 'FN'], fill_value=0)
        table['recall'] = table.TP / (table.TP + table.FN).replace(0, np.nan)
        results[column] = table
    return results


def pareto_front(frame: pd.DataFrame, *, quality='map50_95', cost='latency_ms') -> pd.DataFrame:
    valid = frame.dropna(subset=[quality, cost]).copy()
    keep = []
    for _, row in valid.iterrows():
        dominates = ((valid[quality] >= row[quality]) & (valid[cost] <= row[cost]) &
                     ((valid[quality] > row[quality]) | (valid[cost] < row[cost])))
        keep.append(not dominates.any())
    return valid.loc[keep].sort_values(cost)


def benchmark(checkpoints: dict[str, Path], image_paths: list[Path], destination: Path, *,
              imgsz=640, repeats=30, warmup=5, cpu_threads=4) -> pd.DataFrame:
    """Svi finalisti: isti proces, slike, rezolucija, batch=1, FP32 i broj niti.

    Merimo ceo predict poziv (priprema + model + NMS), bez učitavanja slike sa
    diska i bez crtanja. GPU sinhronizacija sprečava merenje samo slanja posla.
    """
    import torch
    from PIL import Image
    from ultralytics import YOLO

    if not image_paths or repeats < 1 or warmup < 1:
        raise ValueError('Potrebne su slike, zagrevanje i ponavljanja.')
    images = [np.asarray(Image.open(path).convert('RGB'))[:, :, ::-1].copy() for path in image_paths]
    hardware = hardware_info()
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / 'protocol.json', {'hardware': hardware, 'imgsz': imgsz,
               'repeats': repeats, 'warmup': warmup, 'cpu_threads': cpu_threads,
               'images': [str(path) for path in image_paths], 'batch': 1, 'half': False,
               'conf': 0.25, 'iou': 0.7, 'max_det': 300, 'scope': 'predict, preloaded BGR'})
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(cpu_threads)
    rows = []
    try:
        for name, checkpoint in checkpoints.items():
            for device in (['cpu', '0'] if torch.cuda.is_available() else ['cpu']):
                model = YOLO(checkpoint)
                arguments = dict(imgsz=imgsz, device=device, half=False, verbose=False,
                                 conf=0.25, iou=0.7, max_det=300, augment=False)
                for index in range(warmup):
                    model.predict(images[index % len(images)], **arguments)
                if device == '0':
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                durations = []
                with ResourceMonitor() as monitor:
                    for index in range(repeats):
                        if device == '0':
                            torch.cuda.synchronize()
                        started = perf_counter()
                        prediction = model.predict(images[index % len(images)], **arguments)
                        if device == '0':
                            torch.cuda.synchronize()
                        durations.append((perf_counter() - started) * 1000)
                        del prediction
                latency = float(np.median(durations))
                rows.append({'id': name, 'device': device, 'latency_ms': latency,
                             'p95_ms': float(np.percentile(durations, 95)), 'fps': 1000 / latency,
                             'peak_ram_bytes_sampled': monitor.peak_ram,
                             'peak_gpu_allocated_bytes': torch.cuda.max_memory_allocated() if device == '0' else None})
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    finally:
        torch.set_num_threads(previous_threads)
    frame = pd.DataFrame(rows)
    frame.to_csv(destination / 'benchmark.csv', index=False)
    return frame
