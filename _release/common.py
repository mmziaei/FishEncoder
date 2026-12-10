from pathlib import Path
import csv
import hashlib
import json
import os
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / '_research'
MODELS = ROOT / 'models'
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
SESSIONS = ('S03', 'S04', 'S05', 'S06', 'S07')
ADOPTED = 'kd06_replay_mean_decay50'
ENCODER = 's8_mixstyle_gem_bn'
CST = ('fresh_replay', 'kd_original', 'kd_decay', 'kd_reliable_decay',
       'kd_age_reliable_decay', 'kd_cross_session_decay', 'kd_low_strength_decay',
       'kd04_decay50', ADOPTED)
ENCODERS = ('orig_gap', 'orig_gem_bn', 's8_gap', 's8_gap_bn', 's8_gem_bn', ENCODER,
            's8_fusion_gem_bn', 'fishencoder_full')
RESNETS = ('bot_resnet50_k4', 'bot_resnet50_k2', 'resnet50_s16_proto', 'resnet50_s8_matched')
CONTROLS = ('fresh_only', 'joint_all')
DAYS = dict(zip(SESSIONS, (0, 29, 59, 101, 122)))


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def readc(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def writej(path, value):
    path = Path(path)
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, sort_keys=True, default=str)
        f.write('\n')


def writec(path, rows):
    rows = list(rows)
    need(bool(rows), 'Refusing to write an empty result table')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def safe_join(root, relative):
    root = Path(root).resolve()
    p = Path(relative)
    need(not p.is_absolute() and '..' not in p.parts, f'Unsafe path: {relative}')
    q = root / p
    need(q.resolve().is_relative_to(root), f'Path escapes root: {q}')
    return q


def protected_out(out, extra=()):
    out = Path(out).expanduser().resolve()
    for p in (ARCHIVE, MODELS, ROOT / 'results', ROOT / 'data', ROOT / '_release', ROOT / 'experiments', *extra):
        p = Path(p).resolve()
        need(out != p and p not in out.parents and out not in p.parents, f'Output overlaps protected path: {p}')
    need(not out.exists(), f'Output already exists: {out}')
    return out


def native_env():
    # Native modules still see their original relative source tree.
    for p in (ARCHIVE, ARCHIVE / 'src'):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def verify_archive():
    native_env()
    from publication.common import verify_sources
    return verify_sources(ARCHIVE)


def verify_data(path):
    native_env()
    from publication.common import verify_data as verify
    return verify(Path(path).resolve())


def reproduce(out):
    out = protected_out(out)
    subprocess.run([sys.executable, str(ARCHIVE / 'reporting/reproduce_publication.py'),
                    '--root', str(ARCHIVE), '--out', str(out)], cwd=ARCHIVE, check=True)
    return out
