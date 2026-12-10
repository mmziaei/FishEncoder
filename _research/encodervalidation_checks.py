#!/usr/bin/env python3
"""Read-only inventory of previous encoder checkpoints and temporal validation.
No PyTorch, no GPU, no model loading, no archive creation.
"""
import csv
import os
from collections import defaultdict
from pathlib import Path
import argparse

ROOTS = [Path('/home/dev/PycharmProjects') / name for name in (
    'V5CT_V02FAUG', 'Fish_temporal_reidentification',
    'Fish_temporal_reidentification_rev2')]
VARIANTS = ('orig_gap', 'orig_gem_bn', 's8_gem_bn',
            's8_fusion_gem_bn', 'fishencoder_full', 's8_mixstyle_gem_bn')
SESSIONS = ('S03', 'S04', 'S05', 'S06', 'S07')
EXPECTED = {(f, s, q) for f in range(1, 6)
            for i, s in enumerate(SESSIONS[:-1]) for q in SESSIONS[i+1:]}
SKIP = {'.git', '.idea', '__pycache__', '.venv', 'venv', 'data', 'datasets',
        'images', 'videos', 'pool', 'support', 'revision_evidence_exports'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('roots', nargs='*', type=Path, default=ROOTS)
    args = p.parse_args()
    runs, reports = set(), set()
    print('=== SEARCH ROOTS ===')
    for root in args.roots:
        print(f'{root}: {"FOUND" if root.is_dir() else "NOT FOUND"}')
        if not root.is_dir():
            continue
        for dirname, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d.lower() not in SKIP)
            folder = Path(dirname)
            if (folder.name.startswith('train_S') and '_val_S' in folder.name
                    and any(v in dirs for v in VARIANTS)):
                runs.add(folder.parent)
            for filename in files:
                lower = filename.lower()
                if lower.endswith('.csv') and 'validation' in lower and ('temporal' in lower or 'raw' in lower):
                    reports.add(folder / filename)
    print('\n=== ORIGINAL ENCODER CHECKPOINT COVERAGE ===')
    if not runs:
        print('No original-style encoder run directory found.')
    for run in sorted(runs):
        print(f'\nRUN: {run}')
        for v in VARIANTS:
            missing, missing_meta = [], []
            for s in SESSIONS[:-1]:
                base = run / f'train_{s}_val_{s}' / v
                if not (base / 'encoder_variant.json').is_file():
                    missing_meta.append(s)
                for f in range(1, 6):
                    ckpt = base / f'fold_{f:02d}' / 'best_checkpoint.pt'
                    if not ckpt.is_file() or ckpt.stat().st_size == 0:
                        missing.append(f'{s}/F{f}')
            print(f'{v:25s} {20-len(missing):2d}/20 checkpoints; '
                  f'{4-len(missing_meta)}/4 metadata files')
            if missing:
                print('  Missing: ' + ', '.join(missing))
            if missing_meta:
                print('  Metadata missing: ' + ', '.join(missing_meta))
    print('\n=== EXISTING TEMPORAL VALIDATION CSVs ===')
    found_pst = False
    for path in sorted(reports):
        groups = defaultdict(set)
        other = defaultdict(int)
        try:
            with path.open(encoding='utf-8-sig', newline='') as h:
                reader = csv.DictReader(h)
                if not {'variant', 'fold', 'source_session', 'query_session'}.issubset(reader.fieldnames or []):
                    continue
                for row in reader:
                    v = row.get('variant', '')
                    if row.get('study', '').upper() == 'CST' or v not in VARIANTS:
                        other[v] += 1
                        continue
                    try:
                        k = (int(row['fold']), row['source_session'], row['query_session'])
                    except (TypeError, ValueError):
                        continue
                    scope = row.get('gallery_scope') or row.get('split') or 'unspecified'
                    if scope == 'unspecified':
                        scope = 'validation' if path.parent.name == 'validation' else path.parent.name
                    groups[(scope, row.get('seed') or 'unspecified', v)].add(k)
            if groups:
                found_pst = True
                print(f'\nREPORT: {path}')
                for (scope, seed, v), keys in sorted(groups.items()):
                    covered = len(keys & EXPECTED)
                    print(f'  scope={scope}, seed={seed}, {v}: {covered}/50 distinct expected fold-pairs')
                for scope, seed in sorted({(s, n) for s, n, v in groups}):
                    missing = [v for v in VARIANTS if not EXPECTED.issubset(groups.get((scope, seed, v), set()))]
                    print(f'  scope={scope}, seed={seed}: ' + ('all 6 variants have complete pair coverage' if not missing else 'incomplete variants: ' + ', '.join(missing)))
            elif other:
                print(f'\nREPORT (no recognized PST encoder rows): {path}')
                print('  ' + ', '.join(f'{v}: {n}' for v, n in sorted(other.items())))
        except (OSError, UnicodeError, csv.Error) as e:
            print(f'Cannot read {path}: {e}')
    if not found_pst:
        print('No CSV with recognized PST temporal validation rows found.')
    print('\nNOTE: file/pair coverage is not verification of checkpoint contents,')
    print('identity-role isolation, or metric correctness. No model was loaded.')

if __name__ == '__main__':
    main()
