"""Read-only verification helpers for the publication interface."""
from pathlib import Path
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ('S03', 'S04', 'S05', 'S06', 'S07')
ADOPTED = 'kd06_replay_mean_decay50'
ENCODER = 's8_mixstyle_gem_bn'
SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rows(path, delimiter=','):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def verify_sources(root=ROOT):
    records = rows(ROOT / 'publication/original_sources.tsv', '\t')
    for r in records:
        p = Path(root) / r['path']
        need(p.is_file() and sha(p) == r['sha256'], f'Original source missing or changed: {p}')
    return len(records)


def verify_data(data_root):
    data = Path(data_root).expanduser().resolve()
    manifest = rows(ROOT / 'outputs/reviewer_three_seeds_parallel/dataset_manifest.csv')
    expected = {r['path']: r for r in manifest}
    need(len(expected) == len(manifest) == 15550, 'Unexpected archived manifest')
    roles = readj(ROOT / 'reproducibility/identity_roles.json')
    ids = set(roles['1']['train'] + roles['1']['validation'] + roles['1']['test'])
    need(len(ids) == 311, 'Unexpected original identities')
    actual = set()
    for s in SESSIONS:
        for split in ('pool', 'support'):
            d = data / s / split
            need(d.is_dir(), f'Missing dataset directory: {d}')
            need({x.name for x in d.iterdir() if x.is_dir()} == ids, f'Identity directories differ: {d}')
            actual.update(p.relative_to(data).as_posix() for p in d.rglob('*')
                          if p.is_file() and p.suffix.lower() in SUFFIXES)
    need(actual == set(expected), f'Image paths differ: {len(set(expected)-actual)} missing, {len(actual-set(expected))} extra')
    for i, (rel, row) in enumerate(expected.items(), 1):
        p = data / rel
        need(p.stat().st_size == int(row['size']) and sha(p) == row['sha256'], f'Image bytes differ: {rel}')
        if i % 5000 == 0:
            print(f'[DATA AUDIT] {i}/{len(expected)}', flush=True)
    return len(expected)
