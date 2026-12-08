"""Proverena lokalna kopija pripremljenog dataseta, bez izmena izvora."""

import csv
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import shutil
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4
from zipfile import ZipFile
import zlib


def _files(root):
    # Ultralytics kreira *.cache; to nisu slike, anotacije niti deo verzije.
    result = {}
    started = last_message = perf_counter()
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError(f'Dataset ne sme sadržati simboličke linkove: {path}')
        if path.is_file() and path.suffix != '.cache':
            result[path.relative_to(root).as_posix()] = path
        if perf_counter() - last_message >= 5:
            print(f'Popis fajlova: {len(result)}, {perf_counter() - started:.1f} s; {root}', flush=True)
            last_message = perf_counter()
    return result


def _checksum(path, *, crc=False):
    digest = 0 if crc else sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b''):
            if crc:
                digest = zlib.crc32(block, digest)
            else:
                digest.update(block)
    return digest if crc else digest.hexdigest()


def _structure(root, files):
    """Manifest mora pokazivati na kompletan skup slika i anotacija."""
    if 'data.yaml' not in files:
        raise FileNotFoundError(f'Nedostaje data.yaml: {root}')
    with (root / 'manifest.csv').open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError('Manifest je prazan.')
    expected = set()
    for row in rows:
        stem, split = row['filestem'], row['split']
        if split not in ('train', 'val', 'test') or not stem or '/' in stem or '\\' in stem or stem in ('.', '..'):
            raise ValueError('Neispravna putanja u manifestu.')
        for folder, suffix in (('images', '.png'), ('labels', '.txt')):
            name = f'{folder}/{split}/{stem}{suffix}'
            if name in expected:
                raise ValueError(f'Dupliran zapis u manifestu: {name}')
            expected.add(name)
            if name not in files:
                raise FileNotFoundError(f'Nedostaje datoteka: {name}')
    actual = {name for name in files if name.startswith(('images/', 'labels/'))}
    if actual != expected:
        raise ValueError('Skup slika/anotacija ne odgovara manifestu.')


def _directory_index(files, cache, verify_source):
    index = {}
    started = perf_counter()
    for number, (name, path) in enumerate(sorted(files.items()), 1):
        stat = path.stat()
        stamp = [stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
        old = cache.get(name, {})
        # Manifest i YAML se uvek čitaju; ostali izvorni fajlovi samo posle promene.
        digest = old.get('sha256') if old.get('stamp') == stamp else None
        if verify_source or name in ('manifest.csv', 'data.yaml') or not digest:
            digest = _checksum(path)
        index[name] = {'stamp': stamp, 'sha256': digest}
        if number % 2000 == 0:
            print(f'Provera izvora: {number}/{len(files)} fajlova, {perf_counter() - started:.1f} s.', flush=True)
    return index


def _zip_index(archive):
    index = {}
    with ZipFile(archive) as zipped:
        for item in zipped.infolist():
            name = item.filename
            path = PurePosixPath(name)
            if (path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name
                    or (item.external_attr >> 16) & 0o170000 == 0o120000):
                raise ValueError(f'Nebezbedna ZIP putanja: {name}')
            if item.is_dir() or path.suffix == '.cache':
                continue
            if name != path.as_posix() or name in index:
                raise ValueError(f'Duplirana ili nekanonska ZIP putanja: {name}')
            index[name] = {'size': item.file_size, 'crc': item.CRC}
    if not {'manifest.csv', 'data.yaml'} <= index.keys():
        raise ValueError('ZIP mora imati manifest.csv i data.yaml direktno u korenu.')
    return index


def _matches(root, index, archive):
    try:
        files = _files(root)
        _structure(root, files)
        if files.keys() != index.keys():
            return False
        started = perf_counter()
        for number, (name, path) in enumerate(sorted(files.items()), 1):
            item = index[name]
            if archive:
                if path.stat().st_size != item['size'] or _checksum(path, crc=True) != item['crc']:
                    return False
            elif _checksum(path) != item['sha256']:
                return False
            if number % 2000 == 0:
                print(f'Provera lokalne kopije: {number}/{len(files)} fajlova, {perf_counter() - started:.1f} s.', flush=True)
        return True
    except (OSError, ValueError, KeyError):
        return False


def prepare_local_dataset(source: Path, destination: Path, *, verify_source=False):
    """ZIP je autoritativni izvor verzije; direktorijum koristi keš potpisa.

    verify_source=True ponovo računa sve izvorne SHA-256 sume, čak i kada su
    veličina i vremenske oznake nepromenjene. Lokalni sadržaj se uvek čita.
    """
    started = perf_counter()
    archive = source.is_file() and source.suffix.lower() == '.zip'
    if not archive and not source.is_dir():
        raise FileNotFoundError(f'Nedostaje pripremljeni dataset ili ZIP: {source}')
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Izvor i lokalna kopija moraju biti odvojene putanje.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    cache_path = destination.with_name(f'.{destination.name}.source-index.json')
    cache = {}
    try:
        saved = json.loads(cache_path.read_text(encoding='utf-8'))
        if saved.get('source') == str(source) and saved.get('schema') == 1:
            cache = saved['files']
    except (OSError, ValueError, KeyError):
        pass
    print(f'Provera izvora ({"ZIP" if archive else "direktorijum"}): {source}', flush=True)
    if archive:
        index = _zip_index(source)
    else:
        files = _files(source)
        _structure(source, files)
        index = _directory_index(files, cache, verify_source)
    if destination.is_dir() and _matches(destination, index, archive):
        print(f'Lokalna kopija je kompletna i odgovara izvoru; bez kopiranja ({perf_counter() - started:.1f} s).', flush=True)
    else:
        print('Lokalna kopija nedostaje ili nije važeća; priprema nove kopije.', flush=True)
        with TemporaryDirectory(prefix=f'.{destination.name}-', dir=destination.parent) as temporary:
            staging = Path(temporary) / 'dataset'
            staging.mkdir()
            transfer_started = perf_counter()
            if archive:
                # Prenos jednog velikog fajla, pa raspakivanje na lokalnom disku.
                local_zip = Path(temporary) / 'dataset.zip'
                total = source.stat().st_size
                transferred = 0
                last_message = perf_counter()
                with source.open('rb') as reader, local_zip.open('wb') as writer:
                    for block in iter(lambda: reader.read(8 * 1024 * 1024), b''):
                        writer.write(block)
                        transferred += len(block)
                        if perf_counter() - last_message >= 5:
                            print(f'Prenos ZIP-a: {transferred / max(total, 1):.0%}, {transferred / 2**20:.0f} MiB.', flush=True)
                            last_message = perf_counter()
                if _zip_index(local_zip) != index:
                    raise ValueError('ZIP izvor je promenjen tokom prenosa.')
                print(f'ZIP prenet za {perf_counter() - transfer_started:.1f} s; raspakivanje lokalno.', flush=True)
                with ZipFile(local_zip) as zipped:
                    for number, name in enumerate(index, 1):
                        zipped.extract(name, staging)
                        if number % 2000 == 0:
                            print(f'Raspakovano {number}/{len(index)} fajlova.', flush=True)
            else:
                last_message = perf_counter()
                for number, name in enumerate(index, 1):
                    target = staging / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / name, target)
                    if perf_counter() - last_message >= 5:
                        print(f'Kopiranje: {number}/{len(index)} fajlova, {perf_counter() - transfer_started:.1f} s.', flush=True)
                        last_message = perf_counter()
            print(f'Prenos i priprema: {perf_counter() - transfer_started:.1f} s; provera sadržaja.', flush=True)
            if not _matches(staging, index, archive):
                raise ValueError('Nova kopija nije kompletna ili ne odgovara izvoru; stara kopija je sačuvana.')
            backup = None
            if destination.exists():
                backup = destination.with_name(f'{destination.name}.backup-{uuid4().hex[:8]}')
                destination.rename(backup)
                print(f'Prethodna kopija je sačuvana: {backup}', flush=True)
            try:
                staging.rename(destination)
            except BaseException:
                if backup is not None:
                    backup.rename(destination)
                raise
    if not archive:
        temporary_cache = cache_path.with_suffix('.tmp')
        temporary_cache.write_text(json.dumps({'schema': 1, 'source': str(source), 'files': index}), encoding='utf-8')
        temporary_cache.replace(cache_path)
    print(f'Dataset spreman: {destination}; ukupno {perf_counter() - started:.1f} s.', flush=True)
    return destination
