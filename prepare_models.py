#!/usr/bin/env python3
"""Copy only existing locked model weights from the original project into the publication tree."""
import argparse
import shutil
from pathlib import Path
from _release.common import ROOT, MODELS, SEEDS, FOLDS, need, verify_archive, verify_data, readc, safe_join, writec
from _release.weights import PROFILE_GROUPS, load_index, select_files, verified_file, collect, copy_verified


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile', choices=tuple(PROFILE_GROUPS), default='cst')
    p.add_argument('--seed', type=int, choices=SEEDS)
    p.add_argument('--fold', type=int, choices=FOLDS)
    p.add_argument('--source-root', type=Path, help='Original research project containing outputs/')
    p.add_argument('--models-root', type=Path, default=MODELS)
    group=p.add_mutually_exclusive_group()
    group.add_argument('--copy', action='store_true', help='Actually copy original locked checkpoint bytes. Default is plan only.')
    group.add_argument('--check', action='store_true', help='Verify downloaded/collected checkpoints; do not copy anything')
    p.add_argument('--copy-data', action='store_true', help='Also copy the exact already prepared ROI dataset into data/ (optional)')
    p.add_argument('--data-root', type=Path, help='Existing ROI data directory; defaults to SOURCE_ROOT/data with --copy-data')
    p.add_argument('--receipt', type=Path, help='Optional new CSV recording successfully verified weight hashes')
    a=p.parse_args()
    index=load_index(); records=select_files(index,a.profile,a.seed,a.fold)
    print(f'Profile {a.profile}: {len(records)} physical checkpoint/snapshot files; {sum(r["bytes"] for r in records)/2**30:.3f} GiB (from original inventory).')
    if not (a.copy or a.check):
        print('PLAN ONLY. No weights copied, no model execution.'); return
    need(not a.copy_data or a.copy, '--copy-data requires --copy')
    need(not a.copy or a.source_root is not None, '--copy requires --source-root')
    if a.receipt:
        need(not a.receipt.exists(), 'Choose a new receipt filename')
        # Receipt output must not overwrite protected source/evidence.
        from _release.common import protected_out
        receipt=protected_out(a.receipt,extra=(a.source_root,) if a.source_root else ())
        receipt.parent.mkdir(parents=True,exist_ok=True)
    print(f'[SOURCE] {verify_archive()} original protected files verified')
    if a.copy:
        rows=collect(records,a.source_root,a.models_root)
    else:
        rows=[]; cache={}
        for i,r in enumerate(records,1):
            _, info=verified_file(r,a.models_root,cache)
            rows.append(dict(model_path=r['path'],sha256=info['sha256'],bytes=r['bytes'],status='VERIFIED'))
            if i%10==0 or i==len(records): print(f'[MODELS] {i}/{len(records)} verified',flush=True)
    if a.copy_data:
        source=(a.data_root or a.source_root/'data').resolve(); target=(ROOT/'data').resolve()
        need(source!=target and source not in target.parents and target not in source.parents,'Choose a separate ROI source directory')
        print(f'[DATA] verifying {source}')
        verify_data(source)
        manifest=readc(ROOT/'data/manifest.csv')
        remaining=sum(int(r['size']) for r in manifest if not safe_join(target,r['path']).exists())
        need(shutil.disk_usage(target).free >= remaining+512*1024**2,'Insufficient space for data copy')
        for i,r in enumerate(manifest,1):
            copy_verified(safe_join(source,r['path']),safe_join(target,r['path']),r['sha256'],int(r['size']))
            if i%1000==0 or i==len(manifest): print(f'[DATA] {i}/{len(manifest)} verified',flush=True)
        print(f'[DATA] {verify_data(target)} target ROI entries verified')
    if a.receipt: writec(receipt,rows)
    print('COMPLETE. No training, checkpoint selection, or original-file modifications.')

if __name__=='__main__': main()
