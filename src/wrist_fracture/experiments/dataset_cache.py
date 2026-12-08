"""Proverena lokalna kopija pripremljenog dataseta, bez izmena izvora."""

import csv
from hashlib import sha256
import json
import io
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


def _file_difference(expected, actual, root, description):
    """Ograničen broj primera sprečava zatrpavanje Colab izlaza."""
    missing, extra = sorted(set(expected) - set(actual)), sorted(set(actual) - set(expected))
    if not missing and not extra:
        return
    details = [f'{description}; koren={root}; očekivano={len(expected)}, pronađeno={len(actual)}',
               f'nedostaje={len(missing)}, dodatno={len(extra)}']
    for category, names in (('NEDOSTAJE', missing), ('DODATNO', extra)):
        details.extend(f'{category}: {root}/{name!s}' for name in names[:10])
        if len(names) > 10:
            details.append(f'{category}: još {len(names) - 10} fajlova.')
    raise ValueError('\n'.join(details))


def _manifest_structure(handle, files, root):
    reader = csv.DictReader(handle)
    required = {'filestem', 'split'}
    if not required <= set(reader.fieldnames or []):
        raise ValueError(f'{root}/manifest.csv: nedostaju kolone {sorted(required - set(reader.fieldnames or []))}; '
                         f'pronađene kolone={reader.fieldnames!r}.')
    rows = list(reader)
    if not rows:
        raise ValueError(f'Manifest je prazan: {root}/manifest.csv.')
    expected = set()
    for number, row in enumerate(rows, 2):
        stem, split = row['filestem'], row['split']
        if split not in ('train', 'val', 'test') or not stem or '/' in stem or '\\' in stem or stem in ('.', '..'):
            raise ValueError(f'{root}/manifest.csv: CSV zapis {number}, '
                             f'neispravna putanja: filestem={stem!r}, split={split!r}.')
        for folder, suffix in (('images', '.png'), ('labels', '.txt')):
            name = f'{folder}/{split}/{stem}{suffix}'
            if name in expected:
                raise ValueError(f'{root}/manifest.csv: dupliran zapis {number}: {root}/{name}.')
            expected.add(name)
    actual = {name for name in files if name.startswith(('images/', 'labels/'))}
    missing = expected - actual
    if missing:
        # Zadržavamo FileNotFoundError za pozivaoce koji obrađuju nepotpun izvor.
        examples = '\n'.join(
            [f'NEDOSTAJE: {root}/{name}' for name in sorted(missing)[:10]]
            + [f'DODATNO: {root}/{name}' for name in sorted(actual - expected)[:10]])
        raise FileNotFoundError(f'Manifest zahteva {len(expected)} slika/anotacija, pronađeno {len(actual)}; '
                                f'nedostaje={len(missing)}; dodatno={len(actual - expected)}.\n{examples}')
    _file_difference(expected, actual, root, 'Skup slika/anotacija ne odgovara manifestu')


def _structure(root, files):
    """Manifest mora pokazivati na kompletan skup slika i anotacija."""
    for name in ('data.yaml', 'manifest.csv'):
        if name not in files:
            raise FileNotFoundError(f'Nedostaje obavezna datoteka: {root}/{name}')
    with (root / 'manifest.csv').open(encoding='utf-8-sig', newline='') as handle:
        _manifest_structure(handle, files, root)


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
        raise ValueError(f'ZIP {archive} mora imati manifest.csv i data.yaml direktno u korenu; '
                         f'nedostaje={sorted({"manifest.csv", "data.yaml"} - index.keys())}; '
                         f'primeri putanja={list(index)[:10]!r}.')
    print(f'ZIP indeks: {archive}; fajlova={len(index)}, '
          f'raspakovano bajtova={sum(item["size"] for item in index.values())}.', flush=True)
    # Nepodudaranje manifesta i ZIP članova otkrivamo pre skupog prenosa.
    with ZipFile(archive) as zipped:
        with io.TextIOWrapper(zipped.open('manifest.csv'), encoding='utf-8-sig', newline='') as handle:
            _manifest_structure(handle, index, f'{archive}!')
    return index


def _validate_copy(root, index, archive):
    """Stroga provera podiže grešku sa uzrokom, umesto neobjašnjenog False."""
    files = _files(root)
    print(f'Validacija: koren={root}; izvor={"ZIP/CRC32" if archive else "direktorijum/SHA-256"}; '
          f'očekivano={len(index)}, pronađeno={len(files)} fajlova.', flush=True)
    _file_difference(index, files, root, 'Lokalni fajlovi ne odgovaraju indeksu izvora')
    started = perf_counter()
    for number, (name, path) in enumerate(sorted(files.items()), 1):
        item = index[name]
        expected_size = item['size'] if archive else item['stamp'][0]
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(f'Veličina se razlikuje: {path}; očekivano={expected_size} B, '
                             f'pronađeno={actual_size} B; izvorna putanja={name!r}.')
        actual_digest = _checksum(path, crc=archive)
        expected_digest = item['crc'] if archive else item['sha256']
        if actual_digest != expected_digest:
            expected_text = f'{expected_digest:08x}' if archive else expected_digest
            actual_text = f'{actual_digest:08x}' if archive else actual_digest
            raise ValueError(f'{"CRC32" if archive else "SHA-256"} se razlikuje: {path}; '
                             f'očekivano={expected_text}, pronađeno={actual_text}; '
                             f'veličina={actual_size} B; izvorna putanja={name!r}.')
        if number % 2000 == 0:
            print(f'Provera lokalne kopije: {number}/{len(files)} fajlova, {perf_counter() - started:.1f} s.', flush=True)
    _structure(root, files)


def _matches(root, index, archive):
    try:
        _validate_copy(root, index, archive)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f'Neuspešna validacija lokalne kopije {root}: {type(error).__name__}: {error}', flush=True)
        return False
    return True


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
                copied_index = _zip_index(local_zip)
                _file_difference(index, copied_index, local_zip, f'ZIP indeks se promenio tokom prenosa iz {source}')
                for name, expected in index.items():
                    actual = copied_index[name]
                    if actual != expected:
                        raise ValueError(f'ZIP indeks se promenio tokom prenosa: {source}!/{name}; '
                                         f'lokalna arhiva={local_zip}; '
                                         f'očekivano={expected["size"]} B, CRC32={expected["crc"]:08x}; '
                                         f'pronađeno={actual["size"]} B, CRC32={actual["crc"]:08x}.')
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
            try:
                _validate_copy(staging, index, archive)
            except (OSError, ValueError, KeyError, csv.Error) as error:
                raise ValueError(f'Nova kopija nije kompletna ili ne odgovara izvoru. '
                                 f'Izvor={source}; lokalna putanja={staging}; '
                                 f'postojeće odredište {destination} nije menjano.\n'
                                 f'Uzrok ({type(error).__name__}): {error}') from error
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
