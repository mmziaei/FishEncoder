#!/usr/bin/env python3
"""R5-M2: S1 FishEncoder temporal checkpoint sensitivity, 15 native PST runs.

Place next to the exact run_encoder_selection_three_seeds_v2.py in the project.
The original trainer, fold assignments, data, architecture, training settings,
and final checkpoint rule remain unchanged. No future queries are loaded by
training. An in-memory instrumentation hook records lossless temporary state
snapshots. All training and candidate rules are locked before diagnostic test.

--mode plan         no GPU/training
--mode train        train and lock; no temporal test
--mode test         evaluate the locked epochs, aggregate, plot, export
--mode all          train then test, with an intervening immutable lock
--mode report       rebuild reports from verified completed test CSVs
--mode purge        remove ONLY verified temporary snapshots after complete test
--mode self-test    CPU-only delta/selection/aggregation tests

Default records every eligible epoch (30 onward). --every 10 is the faster
sampled alternative; it also records all native selections, new strict primary
maxima, first eligible and last epochs. Keep the same --every for resume.
No test-based reselection. Existing published/locked manuscript experiments
are never overwritten. Retraining need not reproduce historical weights exactly.
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import csv
import hashlib
import importlib.util
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import signal
import statistics as st
import subprocess
import sys
import tempfile
import time
import zipfile

ROOT = Path(__file__).resolve().parent
RUNNER_NAME = 'run_encoder_selection_three_seeds_v2.py'
RUNNER_SHA = 'a7b466f4e138169a3a34d79455004ce2afd2a7b03cf5111f89ee021866d75ad0'
NATIVE_PST_SHA = 'bac538b9769dd677a6f43cba6bf1cb1c8f7807b96d612bcc2f7b052b44b66ce4'
PRETRAINED_SHA = 'c25fd38797503065f9001a6b1606b25cb7344d7f756e2b0226996f598163e155'
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
SOURCE = 'S03'
TARGETS = ('S04', 'S05', 'S06', 'S07')
DAYS = (29, 59, 101, 122)
VARIANT = 's8_mixstyle_gem_bn'
MIN_EPOCH = 30
PLATEAU = .99
TIE_TOL = .0001
METRICS = ('image_map5', 'image_rank1', 'mean_score_rank1')
TYPES = ('early_plateau', 'middle_plateau', 'late_plateau', 'primary_only', 'hierarchical')
TYPES_LABEL = ('Early plateau', 'Middle plateau', 'Late plateau', 'Primary only', 'Hierarchical')
T975_DF4 = 2.7764451051977987
VERSION = '1.0.1'


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def writej(path, obj):
    path = Path(path);
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def readj(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def object_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def readc(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def writec(path, rows):
    rows = list(rows);
    need(rows, f'Empty CSV {path}')
    path = Path(path);
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader();
        writer.writerows(rows)
    tmp.replace(path)


def import_runner(root):
    path = Path(root) / RUNNER_NAME
    need(path.is_file(), f'Missing {path}. Restore the runner from code/ in the encoder result ZIP.')
    need(sha(path) == RUNNER_SHA,
         'Encoder runner differs from the verified completed study. Restore its exact archived file.')
    spec = importlib.util.spec_from_file_location('verified_encoder_runner', path)
    mod = importlib.util.module_from_spec(spec);
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    need(tuple(mod.SEEDS) == SEEDS and tuple(mod.FOLDS) == FOLDS and mod.REUSED == VARIANT, 'Runner study differs')
    need(mod.REFERENCE['source_hashes']['src/causal_identity_disjoint_temporal_cv_rankme.py'] == NATIVE_PST_SHA,
         'Wrong PST reference')
    return mod


def jobs_for(p):
    out = Path(p['out'])
    jobs = []
    for seed, fold in itertools.product(SEEDS, FOLDS):
        rel = f'seed_{seed:04d}/pst/train_{SOURCE}_val_{SOURCE}/{VARIANT}/fold_{fold:02d}'
        jobs.append(dict(seed=seed, fold=fold, source_session=SOURCE, variant=VARIANT,
                         origin='new_training', relative_dir=rel, folder=str(out / 'models' / rel)))
    return jobs


def job_name(r):
    return f's{r["seed"]}_f{r["fold"]}'


def read_history(path):
    rows = readc(path)
    for r in rows:
        r['epoch'] = int(r['epoch']);
        r['is_best'] = int(r['is_best'])
        for k in ('selection_score', 'val_image_map5', 'val_alignment_uniformity_score', 'val_rankme'):
            r[k] = float(r[k])
    need([r['epoch'] for r in rows] == list(range(1, len(rows) + 1)), 'History epochs missing/duplicated')
    need(all(math.isfinite(r['val_image_map5']) and math.isfinite(r['selection_score']) for r in rows if
             r['epoch'] >= MIN_EPOCH), 'Nonfinite eligible validation score')
    return rows


def schedule(rows, every):
    """Fixed sampling + all online native selections, strict maxima and last epoch."""
    eligible = [r for r in rows if r['epoch'] >= MIN_EPOCH]
    need(eligible, 'No eligible epochs')
    out = set();
    strict_best = -math.inf
    for r in eligible:
        ep = r['epoch'];
        new_primary = r['selection_score'] > strict_best
        if new_primary: strict_best = r['selection_score']
        if ep == MIN_EPOCH or ep % every == 0 or r['is_best'] or new_primary:
            out.add(ep)
    out.add(eligible[-1]['epoch'])
    return sorted(out)


def choices(rows, saved, selected):
    eligible = [r for r in rows if r['epoch'] >= MIN_EPOCH]
    byep = {r['epoch']: r for r in eligible}
    need(set(saved) <= set(byep), 'Saved non-eligible epoch')
    selected_rows = [r for r in eligible if r['is_best']]
    need(selected_rows and selected_rows[-1]['epoch'] == selected, 'Native selection/history mismatch')
    primary = max(eligible, key=lambda x: (x['selection_score'], -x['epoch']))
    need(primary['epoch'] in saved and selected in saved, 'Required selection snapshots absent')
    high = [ep for ep in saved if byep[ep]['val_image_map5'] >= PLATEAU]
    # Never silently call non-99% checkpoints a 99% plateau. Explicit fallback.
    near = [ep for ep in saved if byep[ep]['selection_score'] >= primary['selection_score'] - TIE_TOL]
    need(near, 'No primary tie-band candidate')
    candidates = high or near
    return dict(choices=dict(early_plateau=candidates[0], middle_plateau=candidates[(len(candidates) - 1) // 2],
                             late_plateau=candidates[-1], primary_only=primary['epoch'], hierarchical=selected),
                plateau_basis='validation_map5_ge_0.99' if high else 'fallback_primary_tie_band_no_99_percent_snapshot',
                high_plateau_epochs=high, tie_band_epochs=near, n_eligible=len(eligible),
                n_eligible_ge99=sum(r['val_image_map5'] >= PLATEAU for r in eligible),
                max_primary=primary['selection_score'], stop_epoch=eligible[-1]['epoch'])


def same_bits(torch, a, b):
    """Bitwise comparison, including floating signed zeros and all buffers."""
    return (a.shape == b.shape and a.dtype == b.dtype and
            torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),
                        b.detach().contiguous().reshape(-1).view(torch.uint8)))


def atomic_torch_save(torch, path, payload):
    path = Path(path);
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    torch.save(payload, tmp);
    tmp.replace(path)


class SnapshotWriter:
    """Lossless full-state anchor + only tensors differing bitwise from anchor.

    No assumptions about which named blocks are active, nor FP16 conversion.
    Any unexpectedly changed tensor is retained. The official best model is
    still saved by the original trainer. No optimizer state is needed for eval.
    """

    def __init__(self, torch, folder, every):
        self.torch = torch;
        self.folder = Path(folder) / 'temporary_snapshots'
        self.every = every;
        self.anchor = None;
        self.anchor_epoch = None
        self.strict_best = -math.inf;
        self.records = []

    def __call__(self, model, history, config):
        t = self.torch;
        ep = int(history['epoch'])
        if ep < config.min_epochs: return
        primary = float(history['selection_score'])
        need(math.isfinite(primary), 'Nonfinite primary metric')
        new_primary = primary > self.strict_best
        if new_primary: self.strict_best = primary
        last = ep == config.epochs or history['epochs_without_improvement'] >= config.early_stop_patience
        if not (ep == config.min_epochs or ep % self.every == 0 or history['is_best'] or new_primary or last): return
        with t.no_grad():
            state = model.state_dict()
            if self.anchor is None:
                self.anchor_epoch = ep
                self.anchor = {k: v.detach().clone() for k, v in state.items()}
                changed = state;
                kind = 'anchor'
            else:
                need(set(state) == set(self.anchor), 'Native state schema changed during training')
                changed = {k: v for k, v in state.items() if not same_bits(t, v, self.anchor[k])}
                kind = 'delta'
            # Disk guard. The fallback saves more if extra tensors really change.
            nbytes = sum(v.numel() * v.element_size() for v in changed.values())
            self.folder.mkdir(parents=True, exist_ok=True)
            need(shutil.disk_usage(self.folder).free > nbytes + 2 * 1024 ** 3,
                 'Free disk below 2 GiB safety reserve; stop rather than lose evidence')
            payload = dict(epoch=ep, anchor_epoch=self.anchor_epoch, kind=kind,
                           state={k: v.detach().to('cpu', copy=True).contiguous() for k, v in changed.items()})
            name = f'epoch_{ep:04d}.pt';
            path = self.folder / name
            atomic_torch_save(t, path, payload)
            self.records.append(dict(epoch=ep, kind=kind, file=name, bytes=path.stat().st_size, sha256=sha(path),
                                     n_tensors=len(changed)))


def reconstruct(torch, anchor, payload):
    need(payload['anchor_epoch'] == anchor['epoch'], 'Snapshot anchor mismatch')
    if payload['kind'] == 'anchor':
        need(payload['epoch'] == anchor['epoch'], 'Wrong anchor epoch')
        return anchor['state']
    need(payload['kind'] == 'delta' and set(payload['state']) <= set(anchor['state']), 'Invalid delta')
    for k, v in payload['state'].items():
        ref = anchor['state'][k]
        need(v.shape == ref.shape and v.dtype == ref.dtype, f'Delta tensor schema differs: {k}')
    return dict(anchor['state'], **payload['state'])


def install_snapshot_hook(pst, hook):
    # Source has already been checked by the original runner. Exactly one
    # insertion AFTER the original history/selection logic; no disk edit.
    src = inspect.getsource(pst.train_one_fold)
    marker = '        append_csv(history_path, history_row, history_fields)\n'
    need(src.count(marker) == 1, 'Native training-loop injection point differs')
    need('validate_temporal_protocol(config)' in src and 'config.test_every > 0' in src, 'Unexpected causal trainer')
    modified = src.replace(marker, marker + '        _r5_snapshot_hook(model, history_row, config)\n')
    need(modified.replace('        _r5_snapshot_hook(model, history_row, config)\n', '') == src,
         'Unexpected trainer change')
    pst.__dict__['_r5_snapshot_hook'] = hook
    exec(compile(modified, '<verified PST with one R5 snapshot hook>', 'exec'), pst.__dict__)


def verify_checkpoint_contract(runner, p, r):
    return runner.checkpoint_contract_no_runtime(p, r)


def training_contract(runner, p, r, check_files=True):
    folder = Path(r['folder']);
    marker = readj(folder / 'snapshot_complete.json')
    need(marker['job'] == r and marker['design_sha256'] == sha(Path(p['out']) / 'experiment_design.json'),
         'Snapshot contract mismatch')
    need(marker['checkpoint'] == verify_checkpoint_contract(runner, p, r), 'Official checkpoint changed')
    need(marker['history_sha256'] == sha(folder / 'training_history.csv'), 'Training history changed')
    rows = read_history(folder / 'training_history.csv');
    epochs = [x['epoch'] for x in marker['snapshots']]
    need(epochs == schedule(rows, p['every']), 'Snapshot schedule incomplete or different')
    need(marker['candidates'] == choices(rows, epochs, marker['checkpoint']['selected_epoch']),
         'Candidate choices changed')
    if check_files:
        for rec in marker['snapshots']:
            path = folder / 'temporary_snapshots' / rec['file']
            need(path.stat().st_size == rec['bytes'] and sha(path) == rec['sha256'], f'Snapshot changed: {path}')
    return marker


def train_worker(runner, p, r, rt):
    folder = Path(r['folder']);
    torch, pst, *_ = rt
    if (folder / 'snapshot_complete.json').exists():
        training_contract(runner, p, r);
        return
    # Native runner would otherwise reuse a completed checkpoint with no
    # complete snapshot contract. Preserve such an interrupted folder first.
    if (folder / 'encoder_complete.json').exists():
        folder.rename(folder.with_name(folder.name + f'.incomplete_{time.time_ns()}'))
    cfg = runner.config(p, r, pst)
    need(cfg.test_every == 0 and not cfg.test_sessions and cfg.source_session == cfg.validation_session == SOURCE,
         'Future observations in training config')
    need(
        cfg.min_epochs == MIN_EPOCH and cfg.epochs == 300 and cfg.early_stop_patience == 50 and cfg.selection_metric == 'image_mapr' and cfg.selection_map_tolerance == TIE_TOL,
        'Archived selection settings changed')
    pst.validate_temporal_protocol(cfg)
    hook = SnapshotWriter(torch, folder, p['every'])
    install_snapshot_hook(pst, hook)
    # Reuse the runner's model factory, cached pretrained hash verification,
    # exact native training, data-access check and strict best-checkpoint audit.
    runner.train(p, r, rt)
    ck = verify_checkpoint_contract(runner, p, r)
    rows = read_history(folder / 'training_history.csv')
    records = hook.records;
    epochs = [x['epoch'] for x in records]
    need(epochs == schedule(rows, p['every']), 'Incomplete temporary snapshots')
    need(records[0]['kind'] == 'anchor', 'First state must be the anchor')
    snapdir = folder / 'temporary_snapshots'
    anchor = torch.load(snapdir / records[0]['file'], map_location='cpu', weights_only=True)
    selected_rec = next(x for x in records if x['epoch'] == ck['selected_epoch'])
    payload = torch.load(snapdir / selected_rec['file'], map_location='cpu', weights_only=True)
    restored = reconstruct(torch, anchor, payload)
    official = torch.load(folder / 'best_checkpoint.pt', map_location='cpu', weights_only=False)['model']
    need(set(restored) == set(official) and all(same_bits(torch, restored[k], official[k]) for k in official),
         'Lossless snapshot failed exact official checkpoint comparison')
    # Save the immutable validation-only candidate rules before any test.
    writej(folder / 'snapshot_complete.json', dict(job=r, design_sha256=sha(Path(p['out']) / 'experiment_design.json'),
                                                   checkpoint=ck, history_sha256=sha(folder / 'training_history.csv'),
                                                   snapshots=records,
                                                   candidates=choices(rows, epochs, ck['selected_epoch']),
                                                   official_state_bitwise_equal=True,
                                                   temporal_queries_accessed_during_training=False))
    print(f'[TRAIN LOCKED] {job_name(r)}: {len(records)} epochs, {sum(x["bytes"] for x in records) / 2 ** 30:.2f} GiB',
          flush=True)


def fast_metrics(torch, pst, gallery, query):
    """Vectorized primary AP@5; retain native CPU similarity and sort policy.

    Native gallery contains exactly five images per identity. Parity checked
    against the full native evaluator at first and official epochs per job,
    all four horizons. Score fusion uses native centroid construction and sort.
    """
    import torch.nn.functional as F
    counts = collections.Counter(gallery.identities)
    qcounts = collections.Counter(query.identities)
    need(len(counts) == 311 and set(counts.values()) == {5} and set(qcounts.values()) == {5} and set(qcounts) <= set(
        counts), 'Gallery/query counts differ')
    g = F.normalize(gallery.embeddings.float(), dim=1)
    q = F.normalize(query.embeddings.float(), dim=1)
    sim = q @ g.T
    order = sim.argsort(dim=1, descending=True)[:, :5]
    mp = {i: k for k, i in enumerate(sorted(counts))}
    glab = torch.tensor([mp[i] for i in gallery.identities], dtype=torch.long)
    qlab = torch.tensor([mp[i] for i in query.identities], dtype=torch.long)
    correct = glab[order] == qlab[:, None]
    fcorrect = correct.float()
    ap = ((fcorrect.cumsum(1) / torch.arange(1, 6, dtype=torch.float32)) * fcorrect).sum(1).double() / 5
    prototypes, ids = pst.build_prototypes(gallery)
    psim = q @ prototypes.T
    groups = collections.defaultdict(list)
    for k, i in enumerate(query.identities): groups[i].append(k)
    fused = [int(ids[int(psim[ix].mean(0).argsort(descending=True)[0])] == i) for i, ix in sorted(groups.items())]
    return dict(image_map5=float(ap.mean()), image_rank1=float(correct[:, 0].double().mean()),
                mean_score_rank1=st.mean(fused))


def native_metrics(pst, gallery, query, r, target, cfg):
    m, _, _ = pst.evaluate_reid(gallery, query, r['fold'], 'posthoc_plateau_diagnostic', SOURCE, target, cfg.top_k,
                                trajectory_remove_outliers=cfg.trajectory_remove_outliers,
                                trajectory_min_frames_for_removal=cfg.trajectory_min_frames_for_removal)
    need(abs(m.image_mapr - m.image_map5) < 1e-12, 'mAP@R differs from mAP@5 with five reference images')
    return {k: float(getattr(m, k)) for k in METRICS}


def test_contract(p, r, lock_sha):
    folder = Path(r['folder']);
    marker = readj(folder / 'diagnostic_complete.json')
    need(marker['lock_sha256'] == lock_sha, 'Test result lock mismatch')
    for name in ('temporal_epoch_metrics.csv', 'native_metric_parity.csv'):
        need(sha(folder / name) == marker['files'][name], 'Diagnostic output changed: ' + name)
    return marker


def read_partial(path, lock_sha, expected_epochs):
    pr = readj(path)
    need(pr['lock_sha256'] == lock_sha, 'Partial diagnostics from different lock')
    rows = pr['rows'];
    parity = pr['parity']
    need(pr['payload_sha256'] == object_hash(dict(rows=rows, parity=parity)), 'Partial diagnostic results changed')
    done = collections.Counter(int(x['epoch']) for x in rows)
    keys = {(int(x['epoch']), x['query_session']) for x in rows}
    need(set(done) <= set(expected_epochs) and all(n == 4 for n in done.values()) and len(keys) == len(rows) and
         keys == set(itertools.product(done, TARGETS)), 'Partial diagnostics incomplete or wrong epochs')
    need(all(int(x['used_for_model_selection']) == 0 and all(
        math.isfinite(float(x[k])) and 0 <= float(x[k]) <= 1 for k in METRICS) for x in rows),
         'Invalid partial diagnostic metrics')
    return rows, parity, done


def test_worker(runner, p, r, rt, lock_sha):
    folder = Path(r['folder']);
    out = Path(p['out']);
    torch, pst, _, _, dev, _ = rt
    need(sha(out / 'checkpoint_selection_lock.json') == lock_sha, 'Global selection lock changed')
    lock = readj(out / 'checkpoint_selection_lock.json')
    need(lock['jobs'][job_name(r)] == sha(folder / 'snapshot_complete.json'), 'Run not in selection lock')
    if (folder / 'diagnostic_complete.json').exists(): test_contract(p, r, lock_sha); return
    marker = training_contract(runner, p, r, check_files=True)
    roles = runner.ROLES[str(r['fold'])];
    cfg = runner.config(p, r, pst)
    pst.set_seed(r['seed'] + r['fold']);
    torch.backends.cudnn.benchmark = False
    m = runner.model_for(rt, r, cfg, False, True).to(dev).eval()
    records = marker['snapshots'];
    snapdir = folder / 'temporary_snapshots'
    anchor = torch.load(snapdir / records[0]['file'], map_location='cpu', weights_only=True)
    # The complete native checkpoint state is reconstructed exactly. Keep the
    # model alive and load each state strictly; gallery embeddings computed once
    # per epoch and reused for all four forward query sessions.
    rows = [];
    parity = [];
    started = time.monotonic()
    hist = {x['epoch']: x for x in read_history(folder / 'training_history.csv')}
    chosen = marker['candidates']['choices'];
    selected = chosen['hierarchical']
    # Resume completed epochs only if their lock and rows are intact. No test
    # values are used to change the selection lock or training schedule.
    partial = folder / 'diagnostic_progress.json'
    if partial.exists():
        rows, parity, done = read_partial(partial, lock_sha, [x['epoch'] for x in records])
    else:
        done = {}
    with torch.inference_mode():
        for index, rec in enumerate(records):
            ep = rec['epoch']
            if ep in done: continue
            payload = anchor if rec['kind'] == 'anchor' else torch.load(snapdir / rec['file'], map_location='cpu',
                                                                        weights_only=True)
            need(payload['epoch'] == ep, 'Snapshot epoch differs')
            m.load_state_dict(reconstruct(torch, anchor, payload), strict=True)
            m.eval()
            g = runner.embed(rt, cfg, m, SOURCE, 'pool', runner.IDS)
            for target, days in zip(TARGETS, DAYS):
                q = runner.embed(rt, cfg, m, target, 'support', roles['test'])
                vals = fast_metrics(torch, pst, g, q)
                if ep in (records[0]['epoch'], selected) or p['native_metrics']:
                    native = native_metrics(pst, g, q, r, target, cfg)
                    differences = {k: abs(vals[k] - native[k]) for k in METRICS}
                    need(max(differences.values()) <= 1e-7,
                         f'Fast/native metric mismatch: {job_name(r)} ep={ep} {target} {differences}')
                    parity.append(dict(seed=r['seed'], fold=r['fold'], epoch=ep, query_session=target,
                                       **{k + '_absolute_difference': v for k, v in differences.items()}))
                    # At checked epochs use the exact native value.
                    vals = native
                h = hist[ep]
                rows.append(dict(seed=r['seed'], fold=r['fold'], epoch=ep, source_session=SOURCE,
                                 query_session=target, elapsed_days=days, n_gallery_identities=311,
                                 n_gallery_images=len(g.identities), n_query_identities=len(roles['test']),
                                 n_query_images=len(q.identities), val_image_map5=h['val_image_map5'],
                                 val_alignment_uniformity_score=h['val_alignment_uniformity_score'],
                                 val_rankme=h['val_rankme'],
                                 plateau_ge99=int(ep in marker['candidates']['high_plateau_epochs']),
                                 primary_tie_band=int(ep in marker['candidates']['tie_band_epochs']),
                                 checkpoint_types=';'.join(k for k, v in chosen.items() if v == ep),
                                 selected_official=int(ep == selected), used_for_model_selection=0, **vals))
            # Atomic per-epoch checkpoint of numerical results, not weights.
            writej(partial, dict(lock_sha256=lock_sha, rows=rows, parity=parity,
                                 payload_sha256=object_hash(dict(rows=rows, parity=parity))))
            if (index + 1) % 10 == 0 or index == len(records) - 1:
                print(
                    f'[DIAGNOSTIC] {job_name(r)} {index + 1}/{len(records)} epochs; elapsed {time.monotonic() - started:.1f}s',
                    flush=True)
    expected = {(rec['epoch'], target) for rec in records for target in TARGETS}
    need(len(rows) == len(expected) and {(int(x['epoch']), x['query_session']) for x in rows} == expected,
         'Missing or duplicate temporal evaluations')
    need({(x['epoch'], x['query_session']) for x in parity} >= set(
        itertools.product({records[0]['epoch'], selected}, TARGETS)), 'Native parity coverage incomplete')
    writec(folder / 'temporal_epoch_metrics.csv', sorted(rows, key=lambda x: (int(x['epoch']), x['query_session'])))
    writec(folder / 'native_metric_parity.csv', parity)
    writej(folder / 'diagnostic_complete.json', dict(lock_sha256=lock_sha, n_rows=len(rows),
                                                     files={n: sha(folder / n) for n in
                                                            ('temporal_epoch_metrics.csv', 'native_metric_parity.csv')},
                                                     wall_seconds_this_attempt=time.monotonic() - started,
                                                     model_selection_used_test=False))
    partial.unlink(missing_ok=True)


def lock_all(runner, p, jobs, create=False, verify_files=False):
    out = Path(p['out']);
    path = out / 'checkpoint_selection_lock.json'
    # The 15 run contracts are derived only from source-session histories.
    contracts = {}
    for r in jobs:
        training_contract(runner, p, r, check_files=verify_files)
        contracts[job_name(r)] = sha(Path(r['folder']) / 'snapshot_complete.json')
    obj = dict(design_sha256=sha(out / 'experiment_design.json'), jobs=contracts,
               frozen_before_any_diagnostic_test=True,
               statement='Retrospective diagnostic; no changes to original selected models or reported headline results. No test-based reselection.')
    if path.exists():
        need(readj(path) == obj, 'Validation-only lock changed')
    else:
        need(create, 'Run training and freeze selection before testing')
        need(not any((Path(r['folder']) / 'diagnostic_progress.json').exists() or (
                    Path(r['folder']) / 'diagnostic_complete.json').exists() for r in jobs),
             'Cannot create lock after diagnostic testing')
        writej(path, obj)
    return sha(path)


def worker(spec):
    p = spec['params'];
    r = spec['job'];
    mode = spec['phase']
    need(spec['script_sha256'] == sha(__file__) and spec['design_sha256'] == sha(
        Path(p['out']) / 'experiment_design.json'), 'Worker design/source changed')
    runner = import_runner(p['root']);
    runner.verify_sources(p)
    rt = runner.runtime(p)
    if mode == 'train':
        train_worker(runner, p, r, rt)
    elif mode == 'test':
        test_worker(runner, p, r, rt, spec['lock_sha256'])
    else:
        raise RuntimeError('Invalid worker phase')


def run_parallel(runner, p, jobs, phase, lock_sha=None):
    out = Path(p['out']);
    queue = collections.deque();
    completed = 0
    for r in jobs:
        folder = Path(r['folder'])
        if phase == 'train' and (folder / 'snapshot_complete.json').exists():
            training_contract(runner, p, r);
            completed += 1
        elif phase == 'test' and (folder / 'diagnostic_complete.json').exists():
            test_contract(p, r, lock_sha);
            completed += 1
        else:
            queue.append(r)
    if not queue: return
    requested = p['jobs'] if phase == 'train' else p['eval_jobs']
    cap = min(requested, runner.resource_cap(p));
    active = [];
    retries = collections.Counter()
    last_print = 0;
    next_launch = 0;
    blocked = None
    logroot = out / 'logs' / phase;
    logroot.mkdir(parents=True, exist_ok=True)
    try:
        while queue or active:
            for proc, r, log in active[:]:
                status = proc.poll()
                if status is None: continue
                active.remove((proc, r, log))
                if status:
                    tail = log.read_text(errors='replace')[-6000:]
                    key = job_name(r)
                    oom = any(x in tail.lower() for x in
                              ('cuda out of memory', 'outofmemoryerror', 'cudnn_status_alloc_failed'))
                    if oom and cap > 1 and retries[key] < 2:
                        retries[key] += 1;
                        cap -= 1;
                        queue.appendleft(r);
                        next_launch = time.monotonic() + 10
                        print(f'[OOM RETRY] {key}; lower concurrency to {cap}', flush=True);
                        continue
                    raise RuntimeError(f'{phase} worker failed {key}; log {log}\n{tail}')
                if phase == 'train':
                    training_contract(runner, p, r, check_files=False)
                else:
                    test_contract(p, r, lock_sha)
                completed += 1;
                print(f'[COMPLETE] {phase} {completed}/{len(jobs)} {job_name(r)}', flush=True)
            if queue and len(active) < cap and time.monotonic() >= next_launch:
                ok, info = runner.admit(p)
                if ok:
                    blocked = None;
                    r = queue.popleft();
                    tag = job_name(r)
                    specfile = logroot / (tag + '.json')
                    spec = dict(params=dict(p, jobs=cap if phase == 'train' else p['jobs']), job=r, phase=phase,
                                script_sha256=sha(__file__), design_sha256=sha(out / 'experiment_design.json'),
                                lock_sha256=lock_sha)
                    writej(specfile, spec);
                    log = logroot / f'{tag}_{time.time_ns()}.log'
                    env = os.environ.copy();
                    env.update(PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', MPLBACKEND='Agg',
                               **{k: '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                                                   'NUMEXPR_NUM_THREADS')})
                    with log.open('w') as f:
                        proc = subprocess.Popen(
                            [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(specfile)],
                            cwd=p['root'], stdout=f, stderr=subprocess.STDOUT, env=env, start_new_session=True)
                    active.append((proc, r, log));
                    next_launch = time.monotonic() + 2
                    print(f'[START] {phase} {tag} pid={proc.pid}', flush=True)
                elif not active:
                    if blocked is None: blocked = time.monotonic()
                    need(time.monotonic() - blocked < 120, f'Insufficient resources: {info}')
            if time.monotonic() - last_print >= 15:
                info = runner.telemetry(p);
                states = []
                for _, r, log in active:
                    folder = Path(r['folder']);
                    status = 'starting'
                    try:
                        if phase == 'train':
                            status = str(readc(folder / 'training_history.csv')[-1]['epoch'])
                        elif (folder / 'diagnostic_progress.json').exists():
                            status = str(
                                len(readj(folder / 'diagnostic_progress.json')['rows']) // 4) + ' tested epochs'
                    except (OSError, KeyError, IndexError, ValueError):
                        pass
                    states.append(dict(job=job_name(r), progress=status, log=str(log)))
                writej(out / 'progress.json',
                       dict(phase=phase, completed=completed, total=len(jobs), active=states, queued=len(queue),
                            resources=info))
                print(
                    f'[PROGRESS] {phase} {completed}/{len(jobs)} | active {len(active)}/{cap} | queued {len(queue)} | GPU {info["gpu_util_percent"]:.0f}% | free VRAM {info["gpu_free_gib"]:.1f} GiB',
                    flush=True)
                last_print = time.monotonic()
            if queue or active: time.sleep(1)
    finally:
        runner.stop_workers(active)


def stats(values):
    need(len(values) == 5, 'Statistics require five seed-averaged folds')
    mean = st.mean(values);
    sd = st.stdev(values);
    half = T975_DF4 * sd / math.sqrt(5)
    return dict(mean=mean, sd=sd, ci_low=mean - half, ci_high=mean + half, positive_folds=sum(x > 0 for x in values))


def report(p, jobs, lock_sha):
    out = Path(p['out']);
    reportdir = out / 'reports';
    raw = [];
    choices_rows = [];
    spread = [];
    parity = []
    selected_index = {}
    for r in jobs:
        folder = Path(r['folder']);
        test_contract(p, r, lock_sha)
        marker = readj(folder / 'snapshot_complete.json');
        c = marker['candidates'];
        chosen = c['choices']
        rows = readc(folder / 'temporal_epoch_metrics.csv');
        ep_index = {}
        for x in rows:
            for k in (
                    'seed', 'fold', 'epoch', 'elapsed_days',
                    'plateau_ge99', 'primary_tie_band', 'selected_official',
            ):
                x[k] = int(x[k])
            for k in (
                    *METRICS, 'val_image_map5',
                    'val_alignment_uniformity_score', 'val_rankme',
            ):
                x[k] = float(x[k])
            need(all(math.isfinite(x[k]) and 0 <= x[k] <= 1 for k in METRICS), 'Invalid test metric')
            need(x['seed'] == r['seed'] and x['fold'] == r['fold'] and x['source_session'] == SOURCE and int(
                x['used_for_model_selection']) == 0, 'Test row identity or selection flag differs')
            key = (x['epoch'], x['query_session']);
            need(key not in ep_index, 'Duplicate epoch result');
            ep_index[key] = x
        need(set(ep_index) == set(itertools.product([x['epoch'] for x in marker['snapshots']], TARGETS)),
             'Incomplete epoch report')
        raw.extend(rows);
        parity.extend(readc(folder / 'native_metric_parity.csv'))
        for name, ep in chosen.items():
            for target in TARGETS:
                x = ep_index[ep, target]
                row = dict(checkpoint_type=name, plateau_basis=c['plateau_basis'], **x)
                choices_rows.append(row);
                selected_index[r['seed'], r['fold'], name, target] = row
        for target in TARGETS:
            for band, epochs in [('ge99_plateau', c['high_plateau_epochs']),
                                 ('primary_tie_band', c['tie_band_epochs'])]:
                if not epochs: continue
                vals = [100 * ep_index[ep, target]['image_map5'] for ep in epochs]
                spread.append(
                    dict(seed=r['seed'], fold=r['fold'], query_session=target, elapsed_days=DAYS[TARGETS.index(target)],
                         band=band,
                         n_epochs=len(vals), min_percent=min(vals), max_percent=max(vals), mean_percent=st.mean(vals),
                         sd_pp=st.stdev(vals) if len(vals) > 1 else 0., range_pp=max(vals) - min(vals),
                         official_percent=100 * ep_index[chosen['hierarchical'], target]['image_map5']))
    writec(reportdir / 'all_temporal_epochs.csv', raw);
    writec(reportdir / 'checkpoint_type_by_seed_fold.csv', choices_rows)
    writec(reportdir / 'plateau_spread_by_seed_fold.csv', spread);
    writec(reportdir / 'native_metric_parity.csv', parity)
    summaries = [];
    paired = [];
    per_fold = []
    for name, target, metric in itertools.product(TYPES, TARGETS, METRICS):
        values = [100 * st.mean(selected_index[s, f, name, target][metric] for s in SEEDS) for f in FOLDS]
        delta = [100 * st.mean(
            selected_index[s, f, name, target][metric] - selected_index[s, f, 'hierarchical', target][metric] for s in
            SEEDS) for f in FOLDS]
        base = dict(checkpoint_type=name, query_session=target, elapsed_days=DAYS[TARGETS.index(target)], metric=metric)
        summaries.append(dict(**base, mean_percent=st.mean(values), sd_pp=st.stdev(values)))
        paired.append(dict(**base, contrast='candidate_minus_hierarchical', **stats(delta)))
        per_fold.extend(
            dict(**base, fold=f, percent=v, delta_vs_hierarchical_pp=d) for f, v, d in zip(FOLDS, values, delta))
    writec(reportdir / 'checkpoint_type_summary.csv', summaries);
    writec(reportdir / 'paired_contrasts.csv', paired);
    writec(reportdir / 'per_fold.csv', per_fold)
    spread_summary = []
    for target, band in itertools.product(TARGETS, ('ge99_plateau', 'primary_tie_band')):
        rr = [x for x in spread if x['query_session'] == target and x['band'] == band]
        if not rr: continue
        # Mean within-run ranges, not treating epochs as independent samples.
        foldranges = [st.mean(x['range_pp'] for x in rr if x['fold'] == f) for f in FOLDS if
                      any(x['fold'] == f for x in rr)]
        spread_summary.append(
            dict(query_session=target, elapsed_days=DAYS[TARGETS.index(target)], band=band, n_runs=len(rr),
                 n_folds=len(foldranges), mean_range_pp=st.mean(foldranges),
                 sd_of_fold_mean_range_pp=st.stdev(foldranges) if len(foldranges) > 1 else 0.,
                 largest_within_run_range_pp=max(x['range_pp'] for x in rr)))
    writec(reportdir / 'plateau_spread_summary.csv', spread_summary)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True)
    colors = dict(zip(SEEDS, ('tab:blue', 'tab:orange', 'tab:green')))
    for ax, target, days in zip(axes.flat, TARGETS, DAYS):
        for s, f in itertools.product(SEEDS, FOLDS):
            rr = sorted((x for x in raw if x['seed'] == s and x['fold'] == f and x['query_session'] == target),
                        key=lambda x: x['epoch'])
            ax.plot([x['epoch'] for x in rr], [100 * x['image_map5'] for x in rr], color=colors[s], alpha=.5, lw=.9)
            sel = next(x for x in rr if x['selected_official']);
            ax.scatter(sel['epoch'], 100 * sel['image_map5'], marker='D', s=20, color=colors[s], edgecolor='black',
                       linewidth=.4, zorder=4)
        ax.set_title(f'S1 to S{TARGETS.index(target) + 2}: {days} days');
        ax.set_ylim(0, 101);
        ax.grid(alpha=.2)
        ax.set_xlabel('Training epoch');
        ax.set_ylabel('Temporal test mAP@5 (%)')
    handles = [Line2D([0], [0], color=colors[s], label=f'Seed {s}') for s in SEEDS]
    handles.append(Line2D([0], [0], marker='D', color='black', linestyle='None', label='Native selected checkpoint'))
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, .06, 1, 1));
    fig.savefig(reportdir / 'temporal_map5_vs_epoch.png', dpi=400);
    fig.savefig(reportdir / 'temporal_map5_vs_epoch.svg');
    plt.close(fig)
    md = ['# R5-M2 post-hoc checkpoint sensitivity', '',
          f'15 native PST retraining runs; {len(raw)} temporal evaluations.', '',
          'All checkpoint choices were frozen using same-session validation before diagnostic test. The original manuscript results are unchanged.',
          'Means +/- sample SD across five folds after averaging the three seeds. Nominal paired t intervals (df=4); overlapping training folds limit independence. No test-based reselection.',
          '',
          '| Checkpoint | 29 d | 59 d | 101 d | 122 d |', '|---|---:|---:|---:|---:|']
    for name, label in zip(TYPES, TYPES_LABEL):
        vals = [next(x for x in summaries if
                     x['checkpoint_type'] == name and x['query_session'] == target and x['metric'] == 'image_map5') for
                target in TARGETS]
        md.append(
            '| ' + label + ' | ' + ' | '.join(f'{x["mean_percent"]:.2f} +/- {x["sd_pp"]:.2f}' for x in vals) + ' |')
    md.extend(['',
               'Use plateau_spread_summary.csv to report the actual within-run min/max ranges. These are descriptive, not uncertainty across independent epochs.',
               'The early/middle/late choices are sampled plateau epochs; if a 99% plateau is absent, the explicitly flagged primary tie-band fallback is used. Full-grid coverage is guaranteed only when --every 1.',
               ''])
    (reportdir / 'SUMMARY.md').write_text('\n'.join(md), encoding='utf-8')
    # Small export includes all numerical evidence, frozen choices, source hashes
    # and plots, not large checkpoint files or raw fish images.
    dest = out / 'R5_M2_plateau_sensitivity_results.zip';
    tmp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        z.write(Path(__file__).resolve(), 'code/' + Path(__file__).name)
        for name in ('experiment_design.json', 'checkpoint_selection_lock.json', 'run_plan.csv'):
            z.write(out / name, name)
        for file in sorted(reportdir.iterdir()):
            if file.is_file(): z.write(file, 'reports/' + file.name)
        for r in jobs:
            folder = Path(r['folder']);
            base = 'runs/' + job_name(r)
            for name in ('training_history.csv', 'training_summary.json', 'run_config.json', 'identity_roles.csv',
                         'snapshot_complete.json', 'diagnostic_complete.json'):
                z.write(folder / name, base + '/' + name)
    tmp.replace(dest)
    writej(out / 'TEST_COMPLETE.json',
           dict(lock_sha256=lock_sha, n_rows=len(raw), n_runs=len(jobs), results_zip_sha256=sha(dest),
                reports={x.name: sha(x) for x in sorted(reportdir.iterdir()) if x.is_file()},
                test_used_for_selection=False))
    print('\n'.join(md), flush=True);
    print('[EXPORTED]', dest, flush=True)


def purge(p, jobs, lock_sha):
    out = Path(p['out']);
    complete = readj(out / 'TEST_COMPLETE.json')
    need(complete['lock_sha256'] == lock_sha and complete['n_runs'] == 15 and complete['results_zip_sha256'] == sha(
        out / 'R5_M2_plateau_sensitivity_results.zip'), 'Verified complete export required before cleanup')
    for name, digest in complete['reports'].items(): need(sha(out / 'reports' / name) == digest,
                                                          'Report changed; refuse purge')
    for r in jobs: test_contract(p, r, lock_sha)
    # Explicit, restricted deletion of only the named temporary weight files.
    removed = 0;
    freed = 0
    for r in jobs:
        folder = Path(r['folder']);
        marker = readj(folder / 'snapshot_complete.json');
        directory = folder / 'temporary_snapshots'
        for rec in marker['snapshots']:
            path = directory / rec['file']
            need(path.parent == directory and path.name == f'epoch_{rec["epoch"]:04d}.pt', 'Unexpected purge path')
            if path.exists():
                need(sha(path) == rec['sha256'], 'Snapshot changed; refuse to remove')
                freed += path.stat().st_size;
                path.unlink();
                removed += 1
        with contextlib.suppress(OSError):
            directory.rmdir()
    writej(out / 'SNAPSHOTS_PURGED.json', dict(lock_sha256=lock_sha, removed_files=removed, removed_bytes=freed,
                                               official_best_checkpoints_retained=True))
    print(
        f'[PURGED] {removed} temporary files, {freed / 2 ** 30:.2f} GiB. Official checkpoints and all reports retained.')


def self_test():
    import torch
    with tempfile.TemporaryDirectory() as td:
        m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.BatchNorm1d(4)).eval()
        original = {k: v.clone() for k, v in m.state_dict().items()}
        anchor = dict(epoch=30, anchor_epoch=30, kind='anchor', state=original)
        with torch.no_grad(): m[0].weight.add_(.1);m[1].running_mean.add_(.25)
        changed = {k: v.clone() for k, v in m.state_dict().items() if not same_bits(torch, v, original[k])}
        payload = dict(epoch=31, anchor_epoch=30, kind='delta', state=changed)
        f = Path(td) / 'sample.pt';
        atomic_torch_save(torch, f, payload)
        state = reconstruct(torch, anchor, torch.load(f, weights_only=True))
        need(all(same_bits(torch, v, state[k]) for k, v in m.state_dict().items()), 'Delta test failed')
        need(not same_bits(torch, torch.tensor([0.]), torch.tensor([-0.])), 'Signed-zero bitwise check failed')
        rows = [dict(epoch=e, selection_score=.98 if e < 30 else 1. if e >= 32 else .99,
                     val_image_map5=.98 if e < 30 else 1. if e >= 32 else .99, is_best=int(e in (30, 32, 36))) for e in
                range(1, 42)]
        saved = schedule(rows, 10);
        need(saved == [30, 32, 36, 40, 41], f'Sampling mismatch: {saved}')
        c = choices(rows, saved, 36);
        need(c['choices']['primary_only'] == 32 and c['choices']['hierarchical'] == 36 and c['choices'][
            'early_plateau'] == 30 and c['choices']['late_plateau'] == 41, 'Selection test failed')
        need(choices(rows, schedule(rows, 1), 36)['n_eligible'] == 12, 'Every epoch count failed')
        need(stats([1, 1, 1, 1, 1])['mean'] == 1 and stats([1, 1, 1, 1, 1])['sd'] == 0, 'Paired stats test failed')
    print(
        '[SELF TEST PASS] exact state deltas, signed zero, checkpoint schedule, frozen candidate rules, paired aggregation. No GPU or fish data used.')


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--mode', choices=('plan', 'train', 'test', 'all', 'report', 'purge', 'self-test'), default='plan')
    a.add_argument('--root', default=str(ROOT));
    a.add_argument('--data-root');
    a.add_argument('--out');
    a.add_argument('--device', default='cuda:0');
    a.add_argument('--gpu-index', default='0')
    a.add_argument('--jobs', type=int, default=12);
    a.add_argument('--eval-jobs', type=int, default=4)
    a.add_argument('--every', type=int, default=None,
                   help='1: every eligible epoch; 10: sampled plus required selections')
    a.add_argument('--native-metrics', action='store_true',
                   help='Use/check native full evaluator at every epoch (slower); default parity at first and official epochs')
    a.add_argument('--worker', help=argparse.SUPPRESS);
    args = a.parse_args()
    if args.worker: worker(readj(args.worker));return
    if args.mode == 'self-test': self_test();return
    root = Path(args.root).expanduser().resolve();
    out = Path(args.out or root / 'outputs/r5_m2_plateau_sensitivity_s03').expanduser().resolve()
    # Refuse writing into original experiment trees or arbitrary existing outputs.
    originals = [root / 'outputs' / n for n in
                 ('encoder_selection_three_seeds_v2', 'reviewer_three_seeds_parallel', 'reviewer_revision')]
    need(not any(out == x or x in out.parents for x in originals) and out != root and out != root / 'outputs',
         'Choose a separate diagnostic output directory')
    existing = readj(out / 'experiment_design.json') if (out / 'experiment_design.json').exists() else None
    every = args.every if args.every is not None else (existing['every'] if existing else 1)
    native = args.native_metrics or bool(existing and existing['native_metrics'])
    need(every >= 1 and args.jobs >= 1 and args.eval_jobs >= 1, 'Positive sampling interval and job counts required')
    p = dict(root=str(root), out=str(out), data=str(Path(args.data_root or root / 'data').expanduser().resolve()),
             prior=str(root / 'outputs/reviewer_three_seeds_parallel'),
             device=args.device, gpu_index=args.gpu_index, jobs=args.jobs, eval_jobs=args.eval_jobs, cache_gib=3.,
             threads=1, train_workers=2, eval_workers=0, every=every, native_metrics=native)
    jobs = jobs_for(p)
    print(
        f'[PLAN] {len(jobs)} native S03 FishEncoder trainings; every {every} eligible epochs plus required selections; four future sessions; output {out}',
        flush=True)
    if args.mode == 'plan':
        print('[PLAN] no model training, no test inference, no files changed');
        return
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    runner = import_runner(root)
    need(sys.platform.startswith('linux'), 'Use the verified Linux CUDA workstation')
    with runner.exclusive(out):
        if not existing:
            need(args.mode in ('train', 'all'), 'Run --mode train before testing/reporting')
            need(not any(x.name != '.coordinator.lock' for x in out.iterdir()),
                 'Output directory is not empty; use a new dedicated directory')
        design = dict(version=VERSION, script_sha256=sha(__file__), runner_sha256=RUNNER_SHA,
                      native_pst_sha256=NATIVE_PST_SHA,
                      data_digest=runner.REFERENCE['dataset_digest'], roles_hash=runner.REFERENCE['roles_hash'],
                      runtime=runner.REFERENCE['versions'],
                      device_name=runner.REFERENCE['device_name'], pretrained_backbone_sha256=PRETRAINED_SHA,
                      root=p['root'], data=p['data'],
                      every=every, native_metrics=native, seeds=list(SEEDS), folds=list(FOLDS), source=SOURCE,
                      targets=list(TARGETS),
                      plateau_threshold=PLATEAU, primary_tie_tolerance=TIE_TOL, fast_s8=True, train_workers=2,
                      eval_workers=0, cache_gib=3.,
                      execution_jobs=jobs,
                      selection='native source-session validation only; diagnostic candidates frozen before test; never reselect from test')
        if existing:
            need(existing == design, 'Experiment design changed; restore settings/code or use a new output directory')
        else:
            writej(out / 'experiment_design.json', design)
        runner.verify_sources(p)
        if args.mode in ('train', 'all', 'test'):
            runner.verify_data(p)
            rt = runner.runtime(p);
            runner.check_gpu_mapping(p, rt)
            if args.mode in ('train', 'all'):
                need(not (out / 'SNAPSHOTS_PURGED.json').exists(),
                     'Intermediate snapshots were already purged; use report or a new study directory')
                # Verify exact cached pretrained weights as used by the new
                # encoder candidates; historic reused S8 initial bytes not known.
                r = jobs[0];
                cfg = runner.config(p, r, rt[1]);
                rt[1].set_seed(42)
                m = runner.model_for(rt, r, cfg, True, False)
                need(runner.tensor_hash(m.backbone) == PRETRAINED_SHA,
                     'Cached pretrained backbone differs from archived study')
                del m;
                rt[0].cuda.empty_cache()
                writej(out / 'audit/pretrained_backbone.json',
                       dict(backbone_sha256=PRETRAINED_SHA, model=runner.REFERENCE['variants'][VARIANT]['model_name']))
                writec(out / 'run_plan.csv', jobs)
                if not (out / 'checkpoint_selection_lock.json').exists():
                    free = shutil.disk_usage(out).free / 2 ** 30
                    print(
                        f'[DISK] {free:.1f} GiB available. Delta sizes depend on tensors actually changed; 2 GiB reserve enforced.',
                        flush=True)
                    run_parallel(runner, p, jobs, 'train')
                lock_sha = lock_all(runner, p, jobs, create=True, verify_files=True)
                print('[VALIDATION LOCK]', lock_sha, flush=True)
                if args.mode == 'train': return
            else:
                lock_sha = lock_all(runner, p, jobs)
            if not all((Path(r['folder']) / 'diagnostic_complete.json').exists() for r in jobs):
                need(not (out / 'SNAPSHOTS_PURGED.json').exists(),
                     'Snapshots purged before missing tests; use original backup or new study')
                run_parallel(runner, p, jobs, 'test', lock_sha)
            report(p, jobs, lock_sha)
        elif args.mode == 'report':
            report(p, jobs, lock_all(runner, p, jobs))
        elif args.mode == 'purge':
            purge(p, jobs, lock_all(runner, p, jobs))


if __name__ == '__main__':
    def interrupted(*_):
        raise KeyboardInterrupt


    signal.signal(signal.SIGTERM, interrupted)
    try:
        main()
    except KeyboardInterrupt:
        print(
            '\n[STOPPED] Completed runs preserved; incomplete training runs are archived on restart. Diagnostic testing resumes at the last complete epoch.',
            file=sys.stderr)
        sys.exit(130)
