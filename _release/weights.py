"""Read and enforce original checkpoint locks; never train or alter model bytes."""
from pathlib import Path
import hashlib
import os
import tempfile
import shutil
from .common import ROOT, MODELS, CST, ADOPTED, need, readj, sha, safe_join, verify_archive

PROFILE_GROUPS = {
    'main': {'main'},
    'cst': {'main', 'cst'},
    'encoder': {'main', 'encoder'},
    'external': {'main', 'external'},
    'plateau': {'plateau'},
    'all': {'main', 'cst', 'encoder', 'external', 'plateau'},
}


def load_index():
    p = MODELS / 'model_index.json'
    expected = (MODELS / 'catalog.sha256').read_text().strip().split()[0]
    need(sha(p) == expected, 'Publication model index has changed')
    d = readj(p)
    need(d['schema_version'] == 1 and d['adopted'] == ADOPTED, 'Unexpected model index')
    need(tuple(x['id'] for x in d['cst_configurations']) == CST, 'CST configuration list differs')
    records = {x['path']: x for x in d['files']}
    need(len(records) == len(d['files']), 'Duplicate physical checkpoint destination')
    need(len({x['original_path'] for x in d['files']}) == len(d['files']), 'Duplicate physical checkpoint source')
    for e in d['entries']:
        need(e['model_path'] in records, 'Missing canonical checkpoint reference')
    return d


def select_files(index, profile, seed=None, fold=None):
    groups = PROFILE_GROUPS[profile]
    def selected(r):
        p = Path(r['path']).parts
        return (r['profile'] in groups and (seed is None or f'seed_{seed:04d}' in p)
                and (fold is None or f'fold_{fold:02d}' in p))
    return [r for r in index['files'] if selected(r)]


def read_marker(record, root, source=False, cache=None):
    rel = record['marker_path'] if source else record['marker_destination']
    marker = safe_join(root, rel)
    expected = record['marker_sha256']
    key = (str(marker), expected)
    if cache is not None and key in cache:
        return cache[key]
    need(marker.is_file() and sha(marker) == expected, f'Missing or changed locked completion marker: {marker}')
    obj = readj(marker)
    if cache is not None:
        cache[key] = obj
    return obj


def contract(record, root, source=False, cache=None):
    """Resolve an expected checkpoint hash from a frozen lock or hash-locked marker."""
    expected = record['sha256']
    config_hash = record.get('config_hash') or None
    epoch = int(record['epoch'])
    if record.get('marker_kind'):
        m = read_marker(record, root, source, cache)
        k = record['marker_kind']
        if k == 'reviewer':
            h = m['checkpoint_sha256']; config_hash = m['key']['config_hash']
        elif k == 'stage':
            h = m['files']['best_checkpoint.pt']; config_hash = m['key']['config_hash']
        elif k == 'external':
            h = m['files']['best_checkpoint.pt']
            need(int(m['selected_epoch']) == epoch, 'External checkpoint epoch differs from archived evaluation')
        elif k == 'snapshot_official':
            h = m['checkpoint']['checkpoint_sha256']; config_hash = m['checkpoint']['config_hash']
            need(int(m['checkpoint']['selected_epoch']) == epoch, 'Plateau selected checkpoint epoch differs')
            need(m['official_state_bitwise_equal'] is True, 'Missing original snapshot parity audit')
        elif k == 'snapshot':
            rows = [r for r in m['snapshots'] if r['file'] == Path(record['path']).name]
            need(len(rows) == 1, 'Snapshot not found uniquely in frozen marker')
            r = rows[0]; h = r['sha256']
            need(int(r['epoch']) == epoch and int(r['bytes']) == int(record['bytes']), 'Snapshot metadata differs')
            need(m['official_state_bitwise_equal'] is True, 'Missing original snapshot parity audit')
        else:
            raise RuntimeError(f'Unsupported marker kind {k}')
        need(not expected or expected == h, 'Checkpoint hash disagreement between lock and marker')
        expected = h
    need(isinstance(expected, str) and len(expected) == 64 and all(c in '0123456789abcdef' for c in expected),
         'Missing valid expected checkpoint SHA-256')
    return dict(sha256=expected, config_hash=config_hash, epoch=epoch)


def verified_file(record, model_root, cache=None):
    p = safe_join(model_root, record['path'])
    info = contract(record, model_root, cache=cache)
    need(p.is_file(), f'Missing model: {p}. Collect it or download the corresponding model folder.')
    need(p.stat().st_size == int(record['bytes']) and sha(p) == info['sha256'], f'Model bytes differ: {p}')
    return p, info


def copy_verified(source, target, expected, size=None):
    """Copy to a temporary file, verify while copying, publish without replacement."""
    source, target = Path(source), Path(target)
    need(source.is_file(), f'Missing source file: {source}')
    if size is not None:
        need(source.stat().st_size == int(size), f'Source size differs from inventory: {source}')
    if target.exists() or target.is_symlink():
        need(target.is_file() and not target.is_symlink() and (size is None or target.stat().st_size == int(size))
             and sha(target) == expected, f'Existing destination differs, refusing overwrite: {target}')
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix='.' + target.name + '.', suffix='.partial', dir=target.parent)
    tmp = Path(temp)
    h = hashlib.sha256(); n = 0
    try:
        with os.fdopen(fd, 'wb') as out, source.open('rb') as src:
            for b in iter(lambda: src.read(4 * 1024 * 1024), b''):
                h.update(b); n += len(b); out.write(b)
            out.flush(); os.fsync(out.fileno())
        need((size is None or n == int(size)) and h.hexdigest() == expected,
             f'Original file does not match frozen hash: {source}')
        # Do not link the original research file. This is a new, independently copied inode.
        # link(temp, target) provides no-overwrite publication even if another process writes concurrently.
        os.chmod(tmp, 0o644)
        try:
            os.link(tmp, target)
        except FileExistsError:
            need(target.is_file() and not target.is_symlink() and sha(target) == expected,
                 f'Concurrent destination differs: {target}')
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


def collection_plan(records, source_root, model_root):
    """Check every original path and all marker locks before any copy."""
    source_root = Path(source_root).resolve(); model_root = Path(model_root).resolve()
    need(source_root.is_dir(), f'Original project not found: {source_root}')
    need(source_root != model_root and source_root not in model_root.parents and model_root not in source_root.parents,
         'Choose a destination outside the original project')
    from .common import ARCHIVE
    for protected in (ARCHIVE, ROOT/'data', ROOT/'results', ROOT/'_release', ROOT/'experiments', ROOT/'tests'):
        need(model_root != protected and protected not in model_root.parents and model_root not in protected.parents,
             f'Choose a model directory outside protected path: {protected}')
    problems = []; ready = []; cache = {}; marker_plan = {}
    for r in records:
        try:
            original = safe_join(source_root, r['original_path'])
            destination = safe_join(model_root, r['path'])
            need(original.is_file() and original.stat().st_size == int(r['bytes']), f'Missing/changed-size original: {original}')
            info = contract(r, source_root, source=True, cache=cache)
            if r.get('marker_kind'):
                marker_source = safe_join(source_root, r['marker_path'])
                marker_dest = safe_join(model_root, r['marker_destination'])
                old = marker_plan.setdefault(str(marker_dest), (marker_source, marker_dest, r['marker_sha256']))
                need(old == (marker_source, marker_dest, r['marker_sha256']), 'Conflicting completion marker paths')
            ready.append((r, original, destination, info))
        except (RuntimeError, OSError, KeyError, ValueError) as e:
            problems.append(str(e))
    if problems:
        raise RuntimeError(f'Preflight found {len(problems)} problems. No files copied.\n' + '\n'.join(problems[:25]))
    return ready, marker_plan


def collect(records, source_root, model_root):
    ready, marker_plan = collection_plan(records, source_root, model_root)
    root = Path(model_root).resolve(); probe = root
    while not probe.exists(): probe = probe.parent
    remaining = sum(int(r['bytes']) for r, _, p, _ in ready if not p.exists())
    need(shutil.disk_usage(probe).free >= remaining + 512 * 1024**2, 'Insufficient free space (including 512 MiB reserve)')
    # Detect conflicts in all existing destinations before any new copy.
    for r, _, dst, info in ready:
        if dst.exists() or dst.is_symlink():
            need(dst.is_file() and not dst.is_symlink() and dst.stat().st_size == int(r['bytes']) and sha(dst) == info['sha256'],
                 f'Existing checkpoint differs: {dst}')
    for _, dst, h in marker_plan.values():
        if dst.exists() or dst.is_symlink():
            need(dst.is_file() and not dst.is_symlink() and sha(dst) == h, f'Existing marker differs: {dst}')
    for src, dst, h in marker_plan.values():
        copy_verified(src, dst, h)
    receipt=[]
    for i, (r, src, dst, info) in enumerate(ready, 1):
        new = copy_verified(src, dst, info['sha256'], r['bytes'])
        receipt.append(dict(model_path=r['path'], sha256=info['sha256'], bytes=r['bytes'], status='COPIED' if new else 'ALREADY_VERIFIED'))
        if i % 10 == 0 or i == len(ready):
            print(f'[MODELS] {i}/{len(ready)} verified', flush=True)
    return receipt
