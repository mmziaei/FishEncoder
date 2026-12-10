#!/usr/bin/env python3
"""Collect existing publication assets and test the complete inference package.

This never invokes a training entry point, changes a split, selects a checkpoint,
or updates the original project. All new outputs use separate directories.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from collections import Counter
from decimal import Decimal, InvalidOperation
from itertools import zip_longest

from _release.common import (ROOT, ARCHIVE, MODELS, need, readc, readj, sha,
                             safe_join, protected_out, verify_archive, verify_data, writej)
from _release.weights import (load_index, select_files, collection_plan, collect,
                              verified_file, copy_verified)
from release_tools import control_audit as C

TOOLS=ROOT/'release_tools'
RECEIPTS=ROOT/'release_assets/receipts'
DATA=ROOT/'data'
# Known missing original figure files; exact hashes are archived in the original
# completion records. These are additions, never replacements of existing files.
PLATEAU='outputs/r5_m2_plateau_sensitivity_s03/reports/'
V9='outputs/revision_P08_study8_replay_restricted_margins_v9/PROVISIONAL_REVIEW_REQUIRED/'
LOCKED_EXTRAS=(
    (PLATEAU+'temporal_map5_vs_epoch.png','results/09_checkpoint_sensitivity/temporal_map5_vs_epoch.png','3f5e67d09a831d318f9c2ac81908f2d62dd9aeb9ced96a4a406d66224eb98dce'),
    (PLATEAU+'temporal_map5_vs_epoch.svg','results/09_checkpoint_sensitivity/temporal_map5_vs_epoch.svg','fe53dea06bc7b04de340b2dc60c3971201009ffcbfd2419350cb46a32905267a'),
    (V9+'Fig6_matched_stepwise_identity_margins.pdf','results/12_identity_margins_PROVISIONAL/original_visuals/Fig6_matched_stepwise_identity_margins.pdf','6a54de575f7edb7111c83cfa707a35d2e1d66542be44c4eb9a8b924fa4636a9a'),
    (V9+'retrieval_atlas/PST_CST_retrieval_atlas.pdf','results/12_identity_margins_PROVISIONAL/original_visuals/PST_CST_retrieval_atlas.pdf','ed962463babfc226bb18369ed7fe80036cf313f081a1f563bbc4c908ebbae36a'),
    (V9+'failure_cases/FigS_failure_cases_93d.pdf','results/12_identity_margins_PROVISIONAL/original_visuals/FigS_failure_cases_93d.pdf','b533e90a2f2df0ebc9c43ca619e418b5f27433abcdfe345cad4d2b596b77a295'),
    (V9+'failure_cases/FigS_failure_cases_93d.png','results/12_identity_margins_PROVISIONAL/original_visuals/FigS_failure_cases_93d.png','94f58ba3a13657868ac6a62b8a86d0459af2b4c96c1fc2074ece7be40e2938e6'),
    (V9+'failure_cases/Reviewer_failure_cases_93d.pdf','results/12_identity_margins_PROVISIONAL/original_visuals/Reviewer_failure_cases_93d.pdf','06542da6667807d4c3303d152449265567d8d0388e11e2a77272d230045226c9'),
)
OPTIONAL_AUTHOR={
    'qualitative_figure':'results/13_retrieval_examples/author_final/qualitative_figure',
    'qualitative_index':'results/13_retrieval_examples/author_final/selected_rows',
    'supplementary_video':'results/14_automatic_frame_control/supplementary_video/Video_V1',
    'final_fig6':'results/12_identity_margins_PROVISIONAL/author_final/Figure6',
}


def clean_rel(p): return Path(p).relative_to(ROOT).as_posix()


def package_records():
    with (TOOLS/'base_manifest.tsv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f,delimiter='\t'))
    need(len(rows)==1395 and len({r['path'] for r in rows})==1395,'Unexpected base release manifest')
    for r in rows:
        p=safe_join(ROOT,r['path'])
        need(p.is_file() and not p.is_symlink() and p.stat().st_size==int(r['size']) and sha(p)==r['sha256'],f'Original publication file missing or changed: {r["path"]}')
    tools=[]
    for line in (TOOLS/'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        h,rel=line.split('  ',1);p=safe_join(ROOT,rel)
        need(p.is_file() and not p.is_symlink() and sha(p)==h,f'New verification helper differs: {rel}')
        tools.append(dict(path=rel,size=p.stat().st_size,sha256=h))
    tools.append(dict(path='release_tools/SHA256SUMS.txt',size=(TOOLS/'SHA256SUMS.txt').stat().st_size,sha256=sha(TOOLS/'SHA256SUMS.txt')))
    need(len({r['path'] for r in rows+tools})==len(rows)+len(tools),'Duplicate release-tool manifest path')
    print(f'[PACKAGE] {len(rows)} unchanged base files; {len(tools)} additional tool files verified',flush=True)
    return rows+tools


def outside(p):
    p=Path(p).expanduser().resolve()
    need(p!=ROOT and p not in ROOT.parents and ROOT not in p.parents,f'Original source must be outside this publication repository: {p}')
    return p


def item(source,target,expected=None,kind='original_result'):
    source=outside(source);target=safe_join(ROOT,target)
    need(source.is_file() and source.stat().st_size>0,f'Missing/empty source: {source}')
    h=sha(source)
    need(expected is None or h==expected,f'Original hash differs: {source}')
    return dict(source=source,path=clean_rel(target),size=source.stat().st_size,sha256=h,kind=kind,
                original_hash_locked=expected is not None)


def data_rows():
    rows=readc(DATA/'manifest.csv');need(len(rows)==15550 and len({r['path'] for r in rows})==15550,'Incorrect data manifest')
    return rows


def index_records():
    index=load_index();records=select_files(index,'all')
    need(len(records)==2104,'Unexpected full model catalogue')
    matched=[r for r in records if r['path']==C.REID_REL]
    need(len(matched)==1 and matched[0]['sha256']==C.PROVENANCE['reid_sha256'],'Control checkpoint differs from frozen catalogue')
    return index,records


def inventory_plan():
    index,records=index_records();rows=data_rows();markers={r['marker_destination'] for r in records if r.get('marker_kind')}
    print(f'[PLAN] {len(records):,} existing weight/snapshot files ({sum(int(r["bytes"]) for r in records)/2**30:.3f} GiB) and {len(markers):,} completion markers')
    print(f'[PLAN] {len(rows):,} original ROI entries ({sum(int(r["size"]) for r in rows)/2**30:.3f} GiB)')
    print('[PLAN] Two original detector weights, three original input videos, original control CSV/JSON outputs, annotated videos and audit frames')
    print('[PLAN] Control CST uses the existing catalogue path; no duplicate model')
    print('[PLAN] Seven hash-identified supporting visual files, when available; optional final author-selected figure/index/video')
    print('[PLAN] Historical six-way CST results and separate detector-training project remain out of scope')
    return index,records,rows


def collect_plan(a):
    index,records,rows=inventory_plan()
    old=outside(a.source_root);source_data=outside(a.data_root or old/'data')
    original_run=outside(a.control_run);source_videos=outside(a.videos)
    print(f'[SOURCE] {old}\n[DATA] {source_data}\n[CONTROL RESULTS] {original_run}',flush=True)
    # All catalogue paths and original marker contracts are checked before copying.
    ready,markers=collection_plan(records,old,MODELS)
    need(all(safe_join(source_data,r['path']).is_file() and safe_join(source_data,r['path']).stat().st_size==int(r['size']) for r in rows),'Missing or changed-size source ROI file')
    audit=C.audit_run(original_run,original=True)
    extras=[item(a.obb_model,'models/frame_control/obb_best.pt',C.PROVENANCE['obb_sha256'],'detector_weight'),
            item(a.eye_model,'models/frame_control/eye_best.pt',C.PROVENANCE['eye_sha256'],'detector_weight')]
    # Control model is already included by the full catalogue. Assert its exact original path/hash.
    control_record=next(r for r in records if r['path']==C.REID_REL)
    cp=safe_join(old,control_record['original_path'])
    need(sha(cp)==C.PROVENANCE['reid_sha256'],'Original control CST checkpoint hash differs')
    for r in C.PROVENANCE['videos']:
        extras.append(item(safe_join(source_videos,r['name']),f'data/frame_control/videos/{r["name"]}',r['sha256'],'original_video'))
    for rel in audit['files']:
        extras.append(item(safe_join(original_run,rel),f'results/14_automatic_frame_control/original_run/{rel}',kind='original_control_result'))
    missing=[]
    for rel,dst,h in LOCKED_EXTRAS:
        src=safe_join(old,rel)
        if src.is_file():extras.append(item(src,dst,h,'locked_supporting_visual'))
        else:missing.append({'path':rel,'reason':'not found; supporting figure, not required for inference'})
    for k,dst in OPTIONAL_AUTHOR.items():
        p=getattr(a,k,None)
        if p:
            suffix=Path(p).suffix.lower();need(suffix in {'.png','.jpg','.jpeg','.pdf','.svg','.csv','.tsv','.json','.mp4','.avi','.mov','.mkv'},f'Unexpected author file type: {p}')
            extras.append(item(p,dst+suffix,kind='author_supplied_not_independently_locked'))
        else:missing.append({'path':k,'reason':'final author asset not identified; use explicit option if available'})
    need(len({r['path'] for r in extras})==len(extras),'Conflicting auxiliary asset destinations')
    # Check every existing destination for conflict before any new write. The
    # model collector independently checks all existing model/marker hashes.
    for r in extras:
        p=safe_join(ROOT,r['path'])
        if p.exists() or p.is_symlink():need(p.is_file() and not p.is_symlink() and p.stat().st_size==r['size'] and sha(p)==r['sha256'],f'Conflicting destination: {p}')
    for r in rows:
        p=safe_join(DATA,r['path'])
        if p.exists() or p.is_symlink():need(p.is_file() and not p.is_symlink() and p.stat().st_size==int(r['size']) and sha(p)==r['sha256'],f'Conflicting ROI: {p}')
    # Check space at each actual target filesystem (including separately mounted
    # models/data/results), not just the root directory.
    totals=Counter(); probes={}
    def space(p,n):
        if p.exists():return
        q=p.parent
        while not q.exists():q=q.parent
        key=q.stat().st_dev;probes[key]=q;totals[key]+=int(n)
    for r,_,p,_ in ready:space(p,r['bytes'])
    for src,p,_ in markers.values():space(p,src.stat().st_size)
    for r in rows:space(safe_join(DATA,r['path']),r['size'])
    for r in extras:space(safe_join(ROOT,r['path']),r['size'])
    for key,n in totals.items():
        free=shutil.disk_usage(probes[key]).free
        print(f'[SPACE] {probes[key]}: {n/2**30:.3f} GiB new bytes; {free/2**30:.3f} GiB free')
        need(free>=n+512*1024**2,f'Insufficient space on {probes[key]} (includes 512 MiB reserve)')
    print(f'[CONTROL] Original raw results verified: {audit["metrics"]["ALL"]["frames"]:,} frames, {audit["gallery_entries"]:,} gallery entries; {len(extras)} auxiliary files')
    for m in missing:print('[OPEN]',m['path'],'-',m['reason'])
    return old,source_data,records,rows,extras,missing,audit


def save_receipt(extras,missing,audit,model_rows):
    rows=[{k:v for k,v in r.items() if k!='source'} for r in sorted(extras,key=lambda r:r['path'])]
    payload={'schema_version':1,'assets':rows,'model_receipts':sorted(model_rows,key=lambda r:r['model_path']),
             'data_entries':15550,'original_control_metrics':audit['metrics'],'open_items':missing,
             'note':'Control output hashes were recorded at collection; original video/weight hashes and locked visual hashes were independently archived. Author-supplied final figures are not independently certified.'}
    # Remove run-dependent copied/already-present status so repeating the same
    # collection has a deterministic receipt; never overwrite a receipt.
    for r in payload['model_receipts']:r['status']='VERIFIED'
    b=(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+'\n').encode('utf-8')
    h=hashlib.sha256(b).hexdigest();RECEIPTS.mkdir(parents=True,exist_ok=True)
    dest=RECEIPTS/(h+'.json')
    if dest.exists():need(dest.is_file() and sha(dest)==h,'Collection receipt changed')
    else:
        with dest.open('xb') as f:f.write(b)
    print('[RECEIPT]',dest,flush=True)
    return dest


def collect_all(a):
    package_records();verify_archive()
    if a.inventory_only:
        need(a.mode=='plan','--inventory-only only applies to plan');inventory_plan();return
    old,source_data,records,rows,extras,missing,audit=collect_plan(a)
    if a.mode=='plan':print('[PLAN COMPLETE] No files copied.');return
    print('[DATA] Verifying original ROI bytes before any copying',flush=True);verify_data(source_data)
    model_rows=collect(records,old,MODELS)
    for i,r in enumerate(rows,1):
        copy_verified(safe_join(source_data,r['path']),safe_join(DATA,r['path']),r['sha256'],int(r['size']))
        if i%1000==0 or i==len(rows):print(f'[DATA COPY] {i}/{len(rows)} verified',flush=True)
    for i,r in enumerate(extras,1):
        copy_verified(r['source'],safe_join(ROOT,r['path']),r['sha256'],r['size'])
        if i%25==0 or i==len(extras):print(f'[AUXILIARY COPY] {i}/{len(extras)} verified',flush=True)
    verify_data(DATA);C.check_video_weights(MODELS,C.CONTROL_VIDEOS)
    saved=C.audit_run(C.CONTROL_RESULTS,original=True)
    save_receipt(extras,missing,saved,model_rows)
    print('[COLLECTION COMPLETE] Original models, data, and control evidence copied with checksums. No training. See open items before release.',flush=True)


def command(args,log,cwd=ROOT):
    log=Path(log);log.parent.mkdir(parents=True,exist_ok=True)
    args=[str(x) for x in args];print('\n[RUN]', ' '.join(args),flush=True)
    # Preserve the actual stdout/stderr without rewriting scientific outputs.
    with log.open('x',encoding='utf-8') as f:
        f.write('COMMAND: '+json.dumps(args)+'\n');f.flush()
        p=subprocess.Popen(args,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1,
                           env={**os.environ,'PYTHONUNBUFFERED':'1','PYTHONDONTWRITEBYTECODE':'1','MPLBACKEND':'Agg'})
        try:
            for line in p.stdout:sys.stdout.write(line);sys.stdout.flush();f.write(line);f.flush()
            code=p.wait()
        except BaseException:
            p.terminate();p.wait();raise
        f.write(f'\nRETURN_CODE={code}\n')
    need(code==0,f'Command failed (exit {code}); see {log}')
    return code


# Only recalculated report CSVs may differ in floating-point serialization.
# Archived raw evidence, copied diagnostics, images, JSON and native source
# retain exact SHA-256 checks. These tolerances apply to reporting only, never
# to checkpoint verification or GPU prediction/metric comparison.
REPORT_ABS_TOL = Decimal('1e-12')
REPORT_REL_TOL = Decimal('1e-12')
_REPORT_DIRS = {'01_encoder_ablation', '04_pst_temporal_performance',
                '06_cst_validation', '07_matched_pst_cst',
                '08_query_gallery_fusion', '10_external_baselines'}
_REPORT_NAMES = {'raw_selected.csv', 'fold_by_pair.csv', 'by_pair.csv',
                 'fold_by_horizon.csv', 'by_horizon.csv', 'horizon_balanced.csv',
                 'horizon_balanced_by_fold.csv', 'equal_pair.csv',
                 'equal_pair_by_fold.csv', 'paired_component_contrasts.csv',
                 'paired_contrasts.csv', 'temporal_trend.csv',
                 'relative_deficit_reduction.csv', 'restricted_validation_ranking.csv',
                 'fixed_centroid_fusion_gain_by_fold_horizon.csv'}
_REPORT_METRICS = {'image_mapr', 'image_map5', 'image_rank1', 'image_hit5',
                   'image_recall5', 'image_mrr5', 'proto_rank1', 'proto_hit5',
                   'proto_mrr5', 'trajectory_rank1', 'trajectory_hit5',
                   'trajectory_mrr5', 'vote_rank1', 'mean_score_rank1',
                   'rank1_single_query_individual_gallery',
                   'rank1_single_query_centroid_gallery',
                   'rank1_five_query_individual_gallery',
                   'rank1_five_query_centroid_gallery',
                   'mean_true_vs_impostor_margin'}
_REPORT_FLOAT_COLUMNS = (_REPORT_METRICS |
    {m + suffix for m in _REPORT_METRICS for suffix in ('_mean', '_std')} |
    {'spearman_rho', 'theil_sen_pp_per_30_days', 'ols_r_squared', 'delta_pp',
     'sd_pp', 'ci95_low_pp', 'ci95_high_pp', 'pst_map5', 'cst_map5', 'gain_pp',
     'relative_deficit_reduction_percent', 'fusion_gain_pp', 'recalculated',
     'epoch_training_min', 'mean_epoch_sec', 'peak_allocated_gib'} |
    {f'fold_{i}_delta_pp' for i in range(1, 6)})


def recalculated_csv(rel):
    rel = Path(rel)
    return (rel.as_posix() in {'numerical_anchor_checks.csv',
             '05_computational_efficiency/cst_training_cost_by_run.csv',
             '05_computational_efficiency/cst_training_cost_summary.csv'} or
            (len(rel.parts) >= 2 and rel.parts[0] in _REPORT_DIRS and
             rel.name in _REPORT_NAMES))


def compare_report_file(reference, regenerated, relative):
    result = dict(path=Path(relative).as_posix(), reference_sha256=sha(reference),
                  regenerated_sha256=sha(regenerated), status='BYTE_IDENTICAL',
                  differing_float_cells=0, max_abs_difference='0',
                  max_relative_difference='0', examples=[])
    if result['reference_sha256'] == result['regenerated_sha256']:
        return result
    if not recalculated_csv(relative):
        result.update(status='FAIL', reason='Non-recalculated file differs from its frozen SHA-256')
        return result
    max_abs = max_rel = Decimal(0)
    sentinel = object()
    try:
        with reference.open(newline='', encoding='utf-8-sig') as f, regenerated.open(newline='', encoding='utf-8-sig') as g:
            left, right = csv.reader(f, strict=True), csv.reader(g, strict=True)
            header = next(left, sentinel)
            if header is sentinel or header != next(right, sentinel):
                raise ValueError('CSV column names/order differ')
            if len(set(header)) != len(header):
                raise ValueError('Duplicate CSV column names')
            for i, (a, b) in enumerate(zip_longest(left, right, fillvalue=sentinel), 2):
                if a is sentinel or b is sentinel:
                    raise ValueError(f'CSV row count differs at row {i}')
                if len(a) != len(header) or len(b) != len(header):
                    raise ValueError(f'CSV row width differs at row {i}')
                for name, x, y in zip(header, a, b):
                    if x == y:
                        continue
                    location = f'row {i}, column {name!r}: {x!r} vs {y!r}'
                    if name not in _REPORT_FLOAT_COLUMNS or not x or not y:
                        raise ValueError(f'Discrete/text/missing-value mismatch at {location}')
                    try:
                        v, w = Decimal(x), Decimal(y)
                        if not v.is_finite() or not w.is_finite():
                            raise InvalidOperation
                    except InvalidOperation:
                        raise ValueError(f'Non-finite or nonnumeric mismatch at {location}')
                    delta = abs(v-w); scale = max(abs(v), abs(w))
                    relative_delta = delta/scale if scale else Decimal(0)
                    max_abs = max(max_abs, delta); max_rel = max(max_rel, relative_delta)
                    result['differing_float_cells'] += 1
                    result['max_abs_difference'] = str(max_abs)
                    result['max_relative_difference'] = str(max_rel)
                    if len(result['examples']) < 5:
                        result['examples'].append(dict(row=i, column=name, archived=x,
                            regenerated=y, absolute_difference=str(delta)))
                    if delta > max(REPORT_ABS_TOL, REPORT_REL_TOL*scale):
                        raise ValueError(f'Numerical tolerance exceeded at {location}; absolute difference {delta}')
    except (ValueError, csv.Error, UnicodeError, ArithmeticError) as e:
        result.update(status='FAIL', reason=str(e))
        return result
    result['status'] = 'FLOAT_EQUIVALENT' if result['differing_float_cells'] else 'CSV_CONTENT_IDENTICAL'
    return result


def compare_reports(base, regenerated, out):
    # The frozen manifest has 107 original reporting outputs and one separate
    # automatic-control README, which the original report script never writes.
    expected = {r['path'][len('results/'):] for r in base
                if r['path'].startswith('results/') and
                not r['path'].startswith('results/14_automatic_frame_control/')}
    need(len(expected) == 107, 'Unexpected frozen regenerated-report file set')
    found = {p.relative_to(regenerated).as_posix() for p in regenerated.rglob('*') if p.is_file()}
    missing, unexpected = sorted(expected-found), sorted(found-expected)
    records = [compare_report_file(safe_join(ROOT/'results', rel),
                    safe_join(regenerated, rel), rel) for rel in sorted(expected & found)]
    counts = dict(Counter(r['status'] for r in records))
    failures = [r for r in records if r['status'] == 'FAIL']
    passed = not (failures or missing or unexpected)
    audit = dict(status='PASS' if passed else 'FAIL', expected_files=len(expected),
                 actual_files=len(found), absolute_tolerance=str(REPORT_ABS_TOL),
                 relative_tolerance=str(REPORT_REL_TOL),
                 tolerance_rule='abs(a-b) <= max(abs_tol, rel_tol*max(abs(a),abs(b)))',
                 counts=counts, missing_files=missing, unexpected_files=unexpected,
                 original_reference_files_modified=False, files=records)
    writej(out/'REPORT_COMPARISON.json', audit)
    for r in records:
        if r['status'] != 'BYTE_IDENTICAL':
            print(f'[REPORT {r["status"]}] {r["path"]}: {r.get("reason", r["max_abs_difference"])}', flush=True)
    need(passed, f'Regenerated report comparison failed; see {out/"REPORT_COMPARISON.json"}')
    print(f'[REPORT PASS] {len(records)} reports: {counts}; audit: {out/"REPORT_COMPARISON.json"}', flush=True)
    return dict(identical_regenerated_files=counts.get('BYTE_IDENTICAL', 0),
                numerically_equivalent_regenerated_files=counts.get('FLOAT_EQUIVALENT', 0),
                content_identical_regenerated_csvs=counts.get('CSV_CONTENT_IDENTICAL', 0),
                verified_regenerated_files=len(records), report_comparison='PASS',
                report_comparison_audit='REPORT_COMPARISON.json')


def static_checks(out):
    base=package_records();need(verify_archive()==80,'Protected native source count differs')
    command([sys.executable,'reproduce_results.py','--out',out/'regenerated_reports'],out/'logs/reproduce_results.log')
    regenerated=out/'regenerated_reports';rep=readj(regenerated/'REPORT_COMPLETE.json')
    need(rep['verified_collected_files']==1210 and rep['anchor_checks']==36 and rep['training_performed'] is False,'Unexpected archived report verification')
    comparison=compare_reports(base,regenerated,out)
    command([sys.executable,'-m','unittest','discover','-s','tests','-v'],out/'logs/public_tests.log')
    command([sys.executable,'-m','unittest','discover','-s','tests','-v'],out/'logs/native_tests.log',cwd=ARCHIVE)
    command([sys.executable,'experiments/frame_control/test_frame_control_synthetic.py'],out/'logs/control_synthetic.log')
    # Check the later supplied native-loader CLI in addition to the existing public launcher.
    command([sys.executable,'release_tools/control_native_original.py','--help'],out/'logs/control_native_help.log')
    command([sys.executable,'release_tools/test_control_native_synthetic.py'],out/'logs/control_native_synthetic.log')
    return base,dict(protected_native_sources=80,collected_evidence=1210,numerical_anchors=36,static_and_synthetic_tests='PASS',**comparison)


def receipt_assets():
    need(RECEIPTS.is_dir(),'Missing collection receipts. Run collect on the original machine or obtain the complete collected repository.')
    receipts=sorted(RECEIPTS.glob('*.json'));need(bool(receipts),'No collection receipts')
    rows={};receipt_rows=[]
    for p in receipts:
        h=sha(p);need(p.stem==h,'Collection receipt filename/hash mismatch')
        d=readj(p);need(d['schema_version']==1 and d['data_entries']==15550,'Unexpected receipt schema')
        need(len(d['model_receipts'])==2104 and len({r['model_path'] for r in d['model_receipts']})==2104,'Incomplete model receipt')
        for r in d['assets']:
            q=safe_join(ROOT,r['path']);need(q.is_file() and not q.is_symlink() and q.stat().st_size==int(r['size']) and sha(q)==r['sha256'],f'Collected asset changed: {q}')
            if r['path'] in rows:need(rows[r['path']]==r,'Conflicting collection receipts')
            rows[r['path']]=r
        receipt_rows.append(dict(path=clean_rel(p),size=p.stat().st_size,sha256=h))
    # All run outputs referenced by the original raw tables must be covered.
    audit=C.audit_run(C.CONTROL_RESULTS,original=True)
    required={f'results/14_automatic_frame_control/original_run/{x}' for x in audit['files']}
    required.update({'models/frame_control/obb_best.pt','models/frame_control/eye_best.pt'})
    required.update(f'data/frame_control/videos/{x}' for x in C.VIDEO_NAMES)
    need(required<=set(rows),'Missing mandatory control files in collection receipts')
    return list(rows.values())+receipt_rows,audit


def verify_assets(out,base):
    _,records=index_records();rows=[];cache={}
    print('[VERIFY] Hashing every model/snapshot and its original marker',flush=True)
    for i,r in enumerate(records,1):
        p,info=verified_file(r,MODELS,cache)
        rows.append(dict(path=clean_rel(p),size=p.stat().st_size,sha256=info['sha256']))
        if i%25==0 or i==len(records):print(f'[MODEL VERIFY] {i}/{len(records)}',flush=True)
    marker_paths={r['marker_destination']:r['marker_sha256'] for r in records if r.get('marker_kind')}
    for rel,h in sorted(marker_paths.items()):
        p=safe_join(MODELS,rel);need(p.is_file() and sha(p)==h,f'Completion marker differs: {p}')
        rows.append(dict(path=clean_rel(p),size=p.stat().st_size,sha256=h))
    ndata=verify_data(DATA)
    for r in data_rows():rows.append(dict(path='data/'+r['path'],size=int(r['size']),sha256=r['sha256']))
    C.check_video_weights(MODELS,C.CONTROL_VIDEOS)
    extras,audit=receipt_assets()
    # Generate an explicit upload allow-list; transient logs, caches and any
    # unrelated files are not included. No upload is executed.
    all_rows={}
    for r in base+rows+extras:
        row=dict(path=r['path'],size=int(r['size']),sha256=r['sha256'])
        if row['path'] in all_rows:need(all_rows[row['path']]==row,f'Conflicting release manifest path: {row["path"]}')
        all_rows[row['path']]=row
    with (out/'upload_manifest.tsv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=('path','size','sha256'),delimiter='\t');w.writeheader();w.writerows(all_rows[k] for k in sorted(all_rows))
    missing=[dst for _,dst,_ in LOCKED_EXTRAS if dst not in all_rows]
    author_missing=[k for k,p in OPTIONAL_AUTHOR.items() if not any(x.startswith(p+'.') for x in all_rows)]
    extras_on_disk=[]
    for p in ROOT.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(ROOT).as_posix()
        if rel in all_rows or rel.startswith(('runs/','results_regenerated/','.git/','.venv/','.cache/')) or '__pycache__' in p.parts or p.suffix in {'.pyc','.pyo'}:continue
        extras_on_disk.append(rel)
    result=dict(model_files=len(records),completion_markers=len(marker_paths),roi_files=ndata,
                control_weight_files=2,control_reid_already_catalogued=True,control_input_videos=3,
                control_result_files=len(audit['files']),control_original_metrics=audit['metrics']['ALL'],
                upload_files=len(all_rows),upload_bytes=sum(r['size'] for r in all_rows.values()),
                missing_locked_visuals=missing,missing_author_assets=author_missing,unlisted_files=sorted(extras_on_disk),
                note='Upload allow-list is not an approval to distribute. Review licenses and paths. Qualitative V9 review warning remains; historical S3 and standalone detector training excluded.')
    writej(out/'ASSET_VERIFICATION.json',result)
    print('[PASS] Complete collected inference assets verified. Upload manifest:',out/'upload_manifest.tsv',flush=True)
    return result


def evaluation_plan(level):
    # Fixed smoke choices are made without using test scores. Every reported
    # configuration and each model family is exercised; full covers every row.
    from _release.evaluation import select_jobs,references
    idx=load_index();spec=[('pst','test','all','PST.py',{}),('cst','validation','all','CST.py',{}),('cst','test','matched','CST.py',{}),
          ('encoder','validation','all','experiments/encoder_ablation.py',{}),('encoder','test','all','experiments/encoder_ablation.py',{}),
          ('external','test','all','experiments/external_baselines.py',{}),('plateau','test','all','experiments/checkpoint_sensitivity.py',{})]
    if level=='smoke':
        spec=[('pst','test','all','PST.py',dict(source='S03')),('cst','validation','all','CST.py',dict(source='S05')),('cst','test','matched','CST.py',dict(source='S05')),
              ('encoder','validation','all','experiments/encoder_ablation.py',dict(source='S03')),('encoder','test','all','experiments/encoder_ablation.py',dict(source='S03')),
              ('external','test','all','experiments/external_baselines.py',dict(source='S03',regime='pst')),('external','test','all','experiments/external_baselines.py',dict(source='S05',regime='replay')),
              ('plateau','test','all','experiments/checkpoint_sensitivity.py',dict(source='S03',epoch=30)),('plateau','test','all','experiments/checkpoint_sensitivity.py',dict(source='S03',epoch=31))]
    jobs=[]
    for exp,phase,var,script,filters in spec:
        filters=({'seed':42,'fold':1,**filters} if level=='smoke' else filters)
        jj=select_jobs(idx,exp,phase,var,**filters);rr=references(jj,exp,phase)
        label='_'.join([exp,phase]+[str(filters[k]) for k in ('regime','epoch') if k in filters])
        opts=['--phase',phase,'--variant',var]
        for k,v in filters.items():opts+=['--'+k,str(v)]
        jobs.append(dict(label=label,script=script,options=opts,model_jobs=len(jj),rows=sum(map(len,rr.values()))))
    need(sum(j['rows'] for j in jobs)==(136 if level=='smoke' else 7936),'Evaluation plan row count differs')
    return jobs


def control_arguments(videos,out,device,public=False):
    # Reuse every scored-run parameter from the author's saved settings. Only
    # file locations/device are substituted. The earlier integrated launcher
    # fixes S03-S06; the later native-loader script exposes explicit sessions.
    s=C.SETTINGS
    args=['--videos',str(videos),'--obb-model',str(MODELS/'frame_control/obb_best.pt'),
          '--eye-model',str(MODELS/'frame_control/eye_best.pt'),'--reid-model',str(MODELS/C.REID_REL),
          '--repo-root',str(ARCHIVE),'--gallery-root',str(DATA),'--output',str(out),
          '--det-device',device.split(':')[-1] if device.startswith('cuda:') else device,'--reid-device',device]
    for k in ('imgsz','eye_imgsz','det_conf','eye_conf','det_iou','eye_iou','eye_class','obb_class','eye_min_long','eye_max_long','eye_min_cross','eye_max_cross','max_tilt','min_side','min_aspect','expected_ids','batch_size','track_iou','fusion_gap_sec','fusion_max_sec','audit_sec'):
        if s[k] is not None:args+=['--'+k.replace('_','-'),str(s[k])]
    args+=['--gallery-splits',*s['gallery_splits']]
    if not public:args+=['--gallery-sessions',*s['gallery_sessions'],'--show-every',str(s['show_every']),'--show-width',str(s['show_width'])]
    for k in ('deduplicate_gallery','no_fusion'):
        if s[k]:args+=['--'+k.replace('_','-')]
    if public:args+=['--trust-checkpoints','--verify-publication-gallery','--obb-sha256',C.PROVENANCE['obb_sha256'],'--eye-sha256',C.PROVENANCE['eye_sha256'],'--reid-sha256',C.PROVENANCE['reid_sha256']]
    return args


def control_compare(original,new,names):
    # Keep raw score differences separate from internal validity and execution.
    old=C.audit_run(original,original=True);new_audit=C.audit_run(new,names=names)
    comparisons={}
    for v in names:
        comparisons[v]={k:{'archived':old['metrics'][v][k],'reevaluated':x,'delta':(x-old['metrics'][v][k]) if x is not None and old['metrics'][v][k] is not None else None} for k,x in new_audit['metrics'][v].items()}
    def by_key(folder,table,keys,fields):
        result={}
        for r in readc(folder/table):
            if r['video'] not in names:continue
            k=tuple(r[x] for x in keys);need(k not in result,f'Duplicate comparison key {table}: {k}')
            result[k]=tuple(r[x] for x in fields)
        return result
    changed={}
    for table,keys,fields in [('frames.csv',('video','frame'),('has_detection','has_left','detections','accepted_left_rois')),
                              ('detections.csv',('video','frame','detection'),('status','direction','predicted_id','centroid_id','in_set','centroid_in_set')),
                              ('fusion_groups.csv',('video','track','frames'),('predicted_id','in_set','single_hits','centroid_single_hits'))]:
        x=by_key(original,table,keys,fields);y=by_key(new,table,keys,fields)
        changed[table]={'archived_rows':len(x),'reevaluated_rows':len(y),'archived_only':len(x.keys()-y.keys()),'reevaluated_only':len(y.keys()-x.keys()),'changed_common_rows':sum(x[k]!=y[k] for k in x.keys()&y.keys())}
    return dict(per_video=comparisons,row_comparison=changed,all_discrete_rows_match=all(not any(v[k] for k in ('archived_only','reevaluated_only','changed_common_rows')) for v in changed.values()),
                decode_warning=new_audit['decode_warning'],note='Exact discrete prediction/status comparison, not bit-identical detector geometry or floating-point scores.')


def test_control(out,a):
    import cv2,torch,ultralytics
    actual={'opencv':cv2.__version__,'torch':torch.__version__,'ultralytics':ultralytics.__version__}
    original={k:C.PROVENANCE[k] for k in actual}
    need(actual==original or a.allow_runtime_difference,f'Control runtime differs: {actual}; original: {original}. Do not silently change versions.')
    C.check_video_weights(MODELS,C.CONTROL_VIDEOS)
    # Exercise the existing guarded launcher, but reproduce the saved v3 run
    # using the later author-supplied native-loader code (preserved verbatim).
    command([sys.executable,'automatic_frame_control.py',*control_arguments(C.CONTROL_VIDEOS,out/'preflight_control_unused',a.device,public=True),'--preflight-only'],out/'logs/control_public_preflight.log')
    selected=C.VIDEO_NAMES if a.level=='full' else (min(C.VIDEO_NAMES,key=lambda v:C.PER_VIDEO[v][0]),)
    run=out/'frame_control_native'
    with tempfile.TemporaryDirectory(prefix='control_inputs_',dir=out) as d:
        root=Path(d)
        for name in selected:
            src=safe_join(C.CONTROL_VIDEOS,name);dst=safe_join(root,name);dst.parent.mkdir(parents=True,exist_ok=True);dst.symlink_to(src)
        command([sys.executable,'release_tools/control_native_original.py',*control_arguments(root,run,a.device)],out/'logs/control_native_evaluate.log')
    # Archived native code wrote run_settings/provenance with the temporary
    # input path; preserve that record, not a rewritten configuration.
    result=control_compare(C.CONTROL_RESULTS,run,selected)
    result.update(runtime=actual,runtime_matches_original=actual==original,selected_videos=list(selected))
    writej(out/'CONTROL_REEVALUATION.json',result)
    return result


def environment():
    names=('torch','torchvision','timm','numpy','Pillow','pandas','opencv-python','opencv-python-headless','ultralytics','PyYAML','thop')
    versions={}
    for name in names:
        try:versions[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:versions[name]=None
    return {'python':sys.version,'packages':versions,'executable':sys.executable}


def run_tests(a):
    need(a.mode!='test' or a.trust_checkpoints,'Real inference requires --trust-checkpoints for your own hash-verified pickle-capable weights')
    need(a.device=='cpu' or (a.device.startswith('cuda:') and a.device[5:].isdigit()),'Use cpu or an explicit cuda:N device')
    out=protected_out(a.out or ROOT/'runs'/('release_verify' if a.mode=='verify' else ('release_static' if a.mode=='static' else f'release_{a.level}')),extra=(ROOT/'release_tools',ROOT/'release_assets',ROOT/'tests',a.source_root,a.control_run,a.videos))
    out.mkdir(parents=True);writej(out/'ENVIRONMENT.json',environment())
    status={'mode':a.mode,'level':a.level if a.mode=='test' else None,'training':False,'optimizer_steps':0,'checkpoint_reselection':False,'status':'STARTED_NOT_COMPLETE','evaluation_jobs':[]}
    try:
        base,static=static_checks(out);status['static']=static
        if a.mode=='static':status['status']='STATIC_PASS_ASSETS_AND_GPU_NOT_RUN';writej(out/'RELEASE_CHECK.json',status);return
        status['assets']=verify_assets(out,base)
        if a.mode=='verify':status['status']='ASSETS_VERIFIED_GPU_NOT_RUN';writej(out/'RELEASE_CHECK.json',status);return
        command([sys.executable,'-m','publication.smoke','--device',a.device],out/'logs/native_gpu_smoke.log',cwd=ARCHIVE)
        jobs=evaluation_plan(a.level);writej(out/'EVALUATION_PLAN.json',jobs)
        failures=[];drift=[]
        for j in jobs:
            target=out/'evaluations'/j['label'];cmd=[sys.executable,j['script'],'--mode','evaluate',*j['options'],'--data-root',str(DATA),'--models-root',str(MODELS),'--device',a.device,'--cache-gib',str(a.cache_gib),'--trust-checkpoints','--out',str(target)]
            if a.allow_runtime_difference:cmd+=['--allow-runtime-difference']
            rec=dict(j)
            try:
                command(cmd,out/'logs'/f'{j["label"]}.log')
                d=readj(target/'RUN_COMPLETE.json')
                need(d['all_requested_jobs_complete'] is True and d['rows']==j['rows'] and d['model_jobs']==j['model_jobs'] and d['training'] is False and d['optimizer_steps']==0 and d['checkpoint_reselection'] is False,'Evaluation completion contract differs')
                rec.update(status='PASS_EXECUTION',max_abs_delta_pp=d['archived_reference_comparison_max_abs_pp'],numerically_equal=d['numerically_equal_within_1e_minus_8_pp'],runtime_matches=d['runtime']['versions_and_gpu_match'])
                if not rec['numerically_equal'] or not rec['runtime_matches']:drift.append(j['label'])
            except Exception as e:
                rec.update(status='FAILED',error=str(e));failures.append(j['label']);print('[FAILED]',j['label'],e,flush=True)
            status['evaluation_jobs'].append(rec)
        try:
            control=test_control(out,a);status['control']=control
            if not control['all_discrete_rows_match'] or not control['runtime_matches_original'] or control['decode_warning']:drift.append('automatic_frame_control')
        except Exception as e:status['control']={'status':'FAILED','error':str(e)};failures.append('automatic_frame_control');print('[FAILED] automatic_frame_control',e,flush=True)
        status['failed_jobs']=failures;status['numerical_or_runtime_review']=drift
        status['completed_forward_rows']=sum(j['rows'] for j in status['evaluation_jobs'] if j['status']=='PASS_EXECUTION')
        status['status']='FAILED_OR_INCOMPLETE' if failures else ('EXECUTION_PASS_REVIEW_DIFFERENCES' if drift else 'EXECUTION_PASS_CHECKED_METRICS_MATCH')
        writej(out/'RELEASE_CHECK.json',status)
        print('[RELEASE TEST]',status['status'],'Report:',out/'RELEASE_CHECK.json',flush=True)
        need(not failures,'One or more experiment tests failed. Inspect RELEASE_CHECK.json and logs; do not treat as ready for release.')
    except BaseException as e:
        if not (out/'RELEASE_CHECK.json').exists():
            status.update(status='FAILED_OR_INCOMPLETE',error=str(e));writej(out/'RELEASE_CHECK.json',status)
        raise


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('plan','collect','static','verify','test'))
    p.add_argument('--source-root',type=Path,default=Path(C.SETTINGS['repo_root']))
    p.add_argument('--data-root',type=Path,help='Original ROI data path; defaults to source-root/data')
    p.add_argument('--control-run',type=Path,default=Path(C.SETTINGS['output']))
    p.add_argument('--videos',type=Path,default=Path(C.SETTINGS['videos']))
    p.add_argument('--obb-model',type=Path,default=Path(C.SETTINGS['obb_model']))
    p.add_argument('--eye-model',type=Path,default=Path(C.SETTINGS['eye_model']))
    for k in OPTIONAL_AUTHOR:p.add_argument('--'+k.replace('_','-'),type=Path,help='Optional explicit final author file, copied without asserting independent verification')
    p.add_argument('--inventory-only',action='store_true',help='Print catalogue sizes without accessing original cluster files (plan only)')
    p.add_argument('--out',type=Path,help='New directory for verification/test logs and upload manifest')
    p.add_argument('--level',choices=('smoke','full'),default='smoke',help='Smoke tests every experiment family/configuration on fixed seed/fold; full reevaluates all 7,936 supported forward rows and three original videos')
    p.add_argument('--device',default='cuda:0');p.add_argument('--cache-gib',type=float,default=3.)
    p.add_argument('--allow-runtime-difference',action='store_true',help='Acknowledge changed runtime explicitly; discrepancies are reported, not suppressed')
    p.add_argument('--trust-checkpoints',action='store_true',help='Required for real inference with your trusted, original hash-verified weights')
    a=p.parse_args(argv);need(a.cache_gib>=0,'Cache size must be nonnegative')
    if a.mode in ('plan','collect'):collect_all(a)
    else:run_tests(a)

if __name__=='__main__':main()
