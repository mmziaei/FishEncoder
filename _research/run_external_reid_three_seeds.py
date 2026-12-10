#!/usr/bin/env python3
"""External ReID comparison for Fish_temporal_reidentification_rev2.

Uses the actual Luo et al. official Baseline and TripletLoss source, loaded
from a local Git checkout. Does not edit native source or existing experiments.

Modes: plan, setup, audit, train_validate, test, all, report, export, self-test.
Default plan is read-only. See --help. Use the original CUDA environment.
All candidates and training rules are predeclared; no test-based selection.
"""
from __future__ import annotations

import argparse
import base64
import collections
import contextlib
import csv
import gzip
import hashlib
import importlib
import importlib.util
import inspect
import io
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
import time
import types
import zipfile
from dataclasses import asdict, fields, replace

ROOT = Path(__file__).resolve().parent
MODE = 'plan'
VERSION = '1.0.0'
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
SESSIONS = ('S03', 'S04', 'S05', 'S06', 'S07')
DAYS = dict(zip(SESSIONS, (0, 29, 59, 101, 122)))
METRICS = ('image_map5', 'image_rank1', 'mean_score_rank1')
PST_PAIRS = tuple((s, t) for s in SESSIONS[:-1] for t in SESSIONS[SESSIONS.index(s) + 1:])
ADAPT_PAIRS = tuple((s, t) for s, t in PST_PAIRS if s != 'S03')
UPSTREAM = 'https://github.com/michuanhaohao/reid-strong-baseline.git'
WEIGHTS_URL = 'https://download.pytorch.org/models/resnet50-19c8e357.pth'
NATIVE_PST = 'causal_identity_disjoint_temporal_cv_rankme'
NATIVE_CST = 'main_continual_identity_disjoint_temporal_cv_sixway_ablation_rerun'
NATIVE_AB = 'encoder_ablation_identity_disjoint_cv_runner_allsessiontests'
T975_DF4 = 2.7764451051977987
# K4 is the authors' sampling setting at the same effective batch size (64).
VARIANTS = {
    'bot_resnet50_k4': dict(loss='bot', stride=16, head='official', P=16, K=4, dim=2048),
    'bot_resnet50_k2': dict(loss='bot', stride=16, head='official', P=32, K=2, dim=2048),
    'resnet50_s16_proto': dict(loss='proto', stride=16, head='official', P=32, K=2, dim=2048),
    'resnet50_s8_matched': dict(loss='proto', stride=8, head='matched', P=32, K=2, dim=512),
    'resnet50_s16_matched': dict(loss='proto', stride=16, head='matched', P=32, K=2, dim=512),
}
PROFILES = {
    'minimum': ('bot_resnet50_k4', 'resnet50_s16_proto'),
    'core': ('bot_resnet50_k4', 'bot_resnet50_k2', 'resnet50_s16_proto', 'resnet50_s8_matched'),
    'full': tuple(VARIANTS),
}
CAUTION = ('Official Luo BoT architecture and losses, adapted to the native fish training budget, transforms, '
           'validation and retrieval. K4 uses the upstream number of instances; K2 matches FishEncoder. '
           'No center loss or reranking, as in the upstream softmax_triplet recipe. S8 uses the official '
           'ResNet through layer2; S16 retains layer4 with last_stride=1. These controls do not isolate '
           'stride from depth or pretraining. PST and replay have different historical native schedules; '
           'comparisons within each regime are matched. All candidate comparisons are descriptive and '
           'predeclared; the manuscript replay-restricted KD reference was not Study 8\'s validation winner. '
           'Nominal paired fold t intervals average seeds and pairs before uncertainty; overlapping folds '
           'and recording sessions limit independence. Previously observed results are retrospective.')


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p, normalized=False):
    p = Path(p)
    if normalized:
        return hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def oh(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str, separators=(',', ':')).encode()).hexdigest()


def readj(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def writej(p, value):
    p = Path(p);
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + '.tmp');
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + '\n', encoding='utf-8');
    tmp.replace(p)


def readc(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def writec(p, rows):
    p = Path(p);
    p.parent.mkdir(parents=True, exist_ok=True);
    rows = list(rows)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    tmp = p.with_name(p.name + '.tmp')
    with tmp.open('w', encoding='utf-8', newline='') as f:
        if cols:
            w = csv.DictWriter(f, fieldnames=cols);
            w.writeheader();
            w.writerows(rows)
    tmp.replace(p)


def config_from(cls, archived, **changes):
    d = dict(archived);
    d.update(changes)
    need(set(d) == {f.name for f in fields(cls)},
         'Native config schema changed: ' + str(set(d) ^ {f.name for f in fields(cls)}))
    return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


def args_to_settings(a):
    root = Path(a.root).expanduser().resolve()
    out = Path(a.out or root / 'outputs/external_reid_three_seeds_v1').expanduser().resolve()
    data = Path(a.data_root or root / 'data').expanduser().resolve()
    upstream = Path(a.upstream or root / 'external/reid-strong-baseline').expanduser().resolve()
    weights = Path(a.weights or root / 'external/pretrained/resnet50-19c8e357.pth').expanduser().resolve()
    need(a.jobs >= 1 and a.workers >= 0 and a.cache_gib >= 0, 'Invalid resources')
    need(out != root and root not in out.parents or (root / 'outputs') in out.parents,
         'Use an isolated output directory under outputs/')
    need(not (data == out or data in out.parents or out in data.parents), 'Output overlaps dataset')
    need(out.name.startswith('external_reid_'), 'Use a distinct external_reid_* output directory')
    return dict(root=str(root), out=str(out), data=str(data), upstream=str(upstream), weights=str(weights),
                device=a.device, jobs=a.jobs, workers=a.workers, cache_gib=a.cache_gib,
                profile=a.profile, variants=list(PROFILES[a.profile]), min_free_gib=a.min_free_gib,
                allow_runtime_difference=a.allow_runtime_difference, upstream_commit=a.upstream_commit)


def make_jobs(p):
    jobs = []
    for seed, fold, regime, v in itertools.product(SEEDS, FOLDS, ('pst', 'replay'), p['variants']):
        sources = SESSIONS[:-1] if regime == 'pst' else SESSIONS[1:-1]
        for s in sources:
            jobs.append(dict(seed=seed, fold=fold, regime=regime, variant=v, source=s,
                             relative=f'runs/{regime}/{v}/seed_{seed:04d}/fold_{fold:02d}/{s}'))
    return jobs


def folder(p, j): return Path(p['out']) / j['relative']


def targets(j): return SESSIONS[SESSIONS.index(j['source']) + 1:]


def print_plan(p):
    jobs = make_jobs(p)
    print('[PLAN] Native Fish_temporal_reidentification_rev2; official Luo et al. GitHub source.')
    print('[PLAN] 3 seeds x 5 original folds; 311-ID gallery; 5 reference and 5 query images/identity.')
    print('[PLAN] PST: four fits per seed/fold/variant (10 forward pairs). Replay: three fresh fits (6 forward pairs).')
    for v in p['variants']:
        print(f'  {v:26s}: PST 60 + replay 45 = 105 fits; {VARIANTS[v]}')
    print(
        f'[TOTAL] {len(jobs)} new fits; no FishEncoder retraining. Existing archive references included after the lock.')
    # Rough checkpoint storage only: S16 ~100 MB, S8 ~7 MB per selected model; CST also saves final.
    estimate = sum(
        (.105 if VARIANTS[j['variant']]['stride'] == 16 else .012) * (2 if j['regime'] == 'replay' else 1) for j in
        jobs)
    print(
        f'[DISK] Rough checkpoint-only estimate {estimate:.1f} GB; allow additional space for failed runs, histories and exports.')
    print(f'[PATH] {p["root"]}\n[OUT] {p["out"]}\n[UPSTREAM] {p["upstream"]}\n[WEIGHTS] {p["weights"]}')
    print('[PLAN] no writes, no GPU use, no training or inference. ' + CAUTION)


def verify_native(p):
    root = Path(p['root'])
    for rel, expected in CONTRACT['source_hashes'].items():
        path = root / rel
        need(path.is_file() and sha(path, True) == expected,
             f'Native source differs or is missing: {path}. Restore the archived plateau/three-seed repository; do not bypass.')
    roles = readj(root / 'reviewer_reference.json')['roles']
    need(oh(roles) == CONTRACT['roles_hash'], 'Identity role fingerprint differs')
    ids = sorted(sum((roles['1'][k] for k in ('train', 'validation', 'test')), []))
    need(len(ids) == len(set(ids)) == 311, 'Invalid identity count')
    for f in FOLDS:
        r = roles[str(f)];
        need(sorted(sum((r[k] for k in ('train', 'validation', 'test')), [])) == ids, f'Fold {f} not disjoint')
    need(sorted(i for f in FOLDS for i in roles[str(f)]['test']) == ids, 'Test folds do not partition 311 identities')
    return roles, ids


def verify_data(p, ids):
    data = Path(p['data']);
    rows = []
    for s, sp in itertools.product(SESSIONS, ('pool', 'support')):
        d = data / s / sp
        need(d.is_dir() and sorted(x.name for x in d.iterdir() if x.is_dir()) == ids,
             f'Wrong identity directories: {d}')
        for ident in ids:
            fs = sorted(x for x in (d / ident).iterdir() if
                        x.is_file() and x.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'})
            need(len(fs) == 5, f'Expected five images in {d / ident}')
            for x in fs: rows.append(dict(path=x.relative_to(data).as_posix(), size=x.stat().st_size, sha256=sha(x)))
        print(f'[DATA AUDIT] {len(rows)}/{CONTRACT["dataset_images"]}', flush=True)
    need(len(rows) == CONTRACT['dataset_images'] and oh(rows) == CONTRACT['dataset_digest'],
         'Dataset bytes differ from the completed FishEncoder three-seed experiment')
    writec(Path(p['out']) / 'audit/dataset_manifest.csv', rows)
    by = collections.defaultdict(list)
    for r in rows: by[r['sha256']].append(r['path'])
    writej(Path(p['out']) / 'audit/duplicate_bytes.json', dict(groups=[v for v in by.values() if len(v) > 1],
                                                               handling='Dataset unchanged for identical comparison; report any duplicated images as limitations.'))


def git(args, cwd=None):
    return subprocess.check_output(['git', *args], cwd=cwd, text=True).strip()


def upstream_contract(p):
    d = Path(p['upstream']);
    w = Path(p['weights'])
    need((d / '.git').is_dir(), f'Official git checkout not found: {d}. Run --mode setup or transfer the checkout.')
    commit = git(['rev-parse', 'HEAD'], d);
    remote = git(['remote', 'get-url', 'origin'], d)
    need(remote.rstrip('/').removesuffix('.git') in ('https://github.com/michuanhaohao/reid-strong-baseline',
                                                     'git@github.com:michuanhaohao/reid-strong-baseline'),
         f'Unexpected upstream origin {remote}')
    if p['upstream_commit']: need(commit == p['upstream_commit'], 'Requested upstream commit mismatch')
    need(not git(['status', '--porcelain', '--untracked-files=no'], d),
         'Tracked upstream source is modified; use a clean checkout')
    rels = ['modeling/baseline.py', 'modeling/backbones/resnet.py', 'modeling/backbones/senet.py',
            'modeling/backbones/resnet_ibn_a.py', 'layers/triplet_loss.py', 'configs/softmax_triplet.yml']
    for r in rels: need((d / r).is_file(), f'Upstream file missing: {r}')
    need(w.is_file(), f'ImageNet weights not found: {w}. Run --mode setup or transfer the file.')
    h = sha(w);
    need(h.startswith('19c8e357'),
         'ImageNet weights do not match the official ResNet50 checkpoint filename hash prefix')
    return dict(url=UPSTREAM, commit=commit, files={r: sha(d / r) for r in rels}, weights_url=WEIGHTS_URL,
                weights_sha256=h)


def setup(p):
    d = Path(p['upstream']);
    w = Path(p['weights']);
    d.parent.mkdir(parents=True, exist_ok=True)
    if not d.exists(): subprocess.run(['git', 'clone', UPSTREAM, str(d)], check=True)
    if p['upstream_commit']:
        subprocess.run(['git', 'checkout', '--detach', p['upstream_commit']], cwd=d, check=True)
    if not w.exists():
        import torch
        w.parent.mkdir(parents=True, exist_ok=True)
        tmp = w.with_name(w.name + '.part');
        torch.hub.download_url_to_file(WEIGHTS_URL, str(tmp), hash_prefix='19c8e357');
        tmp.replace(w)
    print('[UPSTREAM VERIFIED]', json.dumps(upstream_contract(p), indent=2), flush=True)


def load_upstream(p):
    # Namespace packages isolate the old upstream imports from native modules.
    root = Path(p['upstream']);
    prefix = '_fish_external_luo'
    for suffix in ('', 'modeling', 'modeling.backbones', 'layers'):
        name = prefix + ('.' + suffix if suffix else '');
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(root.joinpath(*suffix.split('.')) if suffix else root)]
        pkg.__package__ = name;
        sys.modules[name] = pkg
    b = importlib.import_module(prefix + '.modeling.baseline')
    l = importlib.import_module(prefix + '.layers.triplet_loss')
    need(hasattr(b, 'Baseline') and hasattr(l, 'TripletLoss') and hasattr(l, 'CrossEntropyLabelSmooth'),
         'Official API changed')
    return b, l


def runtime(p):
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    root = Path(p['root']);
    sys.path.insert(0, str(root));
    sys.path.insert(0, str(root / 'src'))
    import torch, torchvision, numpy, PIL, cv2, timm
    import torch.nn as nn
    import torch.nn.functional as F
    pst = importlib.import_module(NATIVE_PST);
    cst = importlib.import_module(NATIVE_CST);
    ab = importlib.import_module(NATIVE_AB)
    for m in (pst, cst, ab): need(Path(m.__file__).resolve() == root / 'src' / f'{m.__name__}.py',
                                  f'Wrong imported native module {m.__name__}')
    need(ab.MixStyle.__module__ == 'src.augmentations', 'No-op MixStyle fallback forbidden')
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    cv2.setNumThreads(1)
    device = torch.device(p['device']);
    need(device.type == 'cuda' and torch.cuda.is_available(), 'Use the existing CUDA environment')
    torch.cuda.set_device(device);
    torch.backends.cudnn.benchmark = False
    versions = dict(torch=torch.__version__, torchvision=torchvision.__version__, numpy=numpy.__version__,
                    pillow=PIL.__version__, opencv=cv2.__version__, timm=timm.__version__)
    gpu = torch.cuda.get_device_name(device)
    if not p['allow_runtime_difference']:
        need(versions == CONTRACT['versions'] and gpu == CONTRACT['device_name'],
             f'Runtime differs from archived experiment: {versions}, {gpu}. Restore it or explicitly use --allow-runtime-difference and report the difference.')
    import reviewer_eval_cache as ec
    ec.install((pst, cst.baseline), p['cache_gib'])
    official, losses = load_upstream(p)
    # Trusted official ImageNet weights only; torch2.5+ supports weights_only.
    state = torch.load(p['weights'], map_location='cpu', weights_only=True)
    roles, ids = verify_native(p)
    ref = readj(root / 'reviewer_reference.json')
    return types.SimpleNamespace(torch=torch, nn=nn, F=F, pst=pst, cst=cst, ab=ab, device=device, official=official,
                                 losses=losses, state=state, roles=roles, ids=ids, ref=ref,
                                 runtime=dict(versions=versions, gpu=gpu, cuda=torch.version.cuda,
                                              cudnn=torch.backends.cudnn.version()))


def create_model(rt, v, n, pretrained):
    """Instantiate upstream Baseline verbatim, then adapt only the optional head."""
    nn, F, torch = rt.nn, rt.F, rt.torch;
    spec = VARIANTS[v]

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            self.core = rt.official.Baseline(n, 1, '', 'bnneck', 'after', 'resnet50', 'none')
            if pretrained:
                own = self.core.base.state_dict();
                supplied = {k: x for k, x in rt.state.items() if not k.startswith('fc.')}
                missing = set(own) - set(supplied);
                extra = set(supplied) - set(own)
                need(not extra and all(k.endswith('num_batches_tracked') for k in missing),
                     f'ImageNet key mismatch: {missing}, {extra}')
                self.core.base.load_state_dict({**own, **supplied}, strict=True)
            if spec['head'] == 'matched':
                if spec['stride'] == 8:
                    self.core.base.layer3 = nn.Identity();
                    self.core.base.layer4 = nn.Identity();
                    ch = 512
                else:
                    ch = 2048
                # Discard the unused original head; use native FishEncoder head.
                self.core.gap = nn.Identity();
                self.core.bottleneck = nn.Identity();
                self.core.classifier = nn.Identity()
                self.mixstyle = rt.ab.MixStyle(p=.5, alpha=.3)
                self.reduce = nn.Conv2d(ch, 512, kernel_size=1, bias=False)
                self.gem = rt.ab.GeM(512);
                self.bnneck = nn.BatchNorm1d(512)
                self.proto_classifier = rt.ab.AdaCos(512, n, m=.2, init_s=30.)
            elif spec['loss'] == 'proto':
                self.core.classifier.requires_grad_(False)

        @property
        def backbone(self):
            return self.core.base

        def forward_all(self, x, labels=None):
            if spec['head'] == 'matched':
                pre = self.gem(self.reduce(self.mixstyle(self.core.base(x)))).flatten(1)
                bn = self.bnneck(pre);
                logits = self.proto_classifier(bn, labels)
            else:
                pre = self.core.gap(self.core.base(x)).flatten(1)
                bn = self.core.bottleneck(pre);
                logits = self.core.classifier(bn)
            return pre, bn, F.normalize(bn, dim=1), logits

        def forward_embed_bn(self, x):
            if spec['head'] == 'official' and not self.training:
                return F.normalize(self.core(x), dim=1)
            if spec['head'] == 'matched':
                # Avoid invoking the classifier during evaluation/continual metric learning.
                pre = self.gem(self.reduce(self.mixstyle(self.core.base(x)))).flatten(1)
                return F.normalize(self.bnneck(pre), dim=1)
            pre = self.core.gap(self.core.base(x)).flatten(1)
            return F.normalize(self.core.bottleneck(pre), dim=1)

        def forward(self, x):
            return self.forward_embed_bn(x)

        def forward_with_logits(self, x, labels=None):
            _, _, e, logits = self.forward_all(x, labels);
            return e, logits

        def official_train(self, x):
            # Exact upstream training forward: returns logits and pre-BN global features.
            need(spec['loss'] == 'bot' and self.training, 'Wrong BoT training mode')
            return self.core(x)

    return Adapter()


def native_config(p, j, rt):
    spec = VARIANTS[j['variant']];
    f = folder(p, j);
    s = j['source']
    common = dict(data_root=p['data'], output_root=str(f.parent), seed=j['seed'], folds_to_run=(j['fold'],),
                  test_every=0, num_workers_train=p['workers'], num_workers_eval=0, plot_every=0, save_plot_pdf=False,
                  plots_only=False, overwrite=False, emb_dim=spec['dim'], pk_P=spec['P'], pk_K=spec['K'])
    if spec['loss'] == 'bot':
        common.update(proto_tri_w=0., tri_w=1., ce_w=1., tri_margin=.3, label_smoothing=.1, soft_triplet_epochs=0)
    if j['regime'] == 'pst':
        d = rt.ref['pst_configs'][f'train_{s}_val_{s}/s8_mixstyle_gem_bn']
        cfg = config_from(rt.pst.Config, d, **common, test_sessions=())
    else:
        d = rt.ref['cst_configs']['fresh_replay']
        cfg = config_from(rt.cst.Config, d, **common, baseline_output_root=str(f.parent), encoder_variant=j['variant'],
                          distill_emb_alpha=0., use_sequential_initialization=False)
        need(
            cfg.replay_per_session == 4 and cfg.replay_selection_mode == 'fixed_sorted' and tuple(cfg.train_splits) == (
                'pool',), 'Replay rule changed')
    need(cfg.img_size == 128 and cfg.gallery_images_per_identity == 5 and cfg.top_k == 5 and cfg.pk_P * cfg.pk_K == 64,
         'Unexpected protocol')
    return cfg


def official_task(rt, m, x, y):
    # Use authors' *actual* published classes. FP32 distance and CE for AMP stability.
    logits, raw = m.official_train(x)
    trip = rt.losses.TripletLoss(margin=.3)(raw.float(), y, normalize_feature=False)[0]
    ce = rt.losses.CrossEntropyLabelSmooth(logits.shape[1], epsilon=.1, use_gpu=(x.device.type == 'cuda'))(
        logits.float(), y)
    e = rt.F.normalize(raw.float(), dim=1)  # diagnostic only, never input to official triplet
    return e, logits, trip, ce


def replace_between(source, start, end, replacement):
    need(source.count(start) == 1 and source.count(end) == 1, 'Native loss hook anchors changed')
    a = source.index(start);
    b = source.index(end, a);
    need(b > a, 'Invalid native loss hook')
    return source[:a] + replacement + source[b:]


def install_train_hooks(p, j, rt):
    """Patch only in a dedicated worker process. No native file modifications."""
    v = j['variant'];
    bot = VARIANTS[v]['loss'] == 'bot'
    if j['regime'] == 'pst':
        mod = rt.pst;
        name = 'train_one_fold';
        fn = getattr(mod, name)
        mod.build_model = lambda n, c, dev: create_model(rt, v, n, True).to(dev)
        if not bot: return
        src = inspect.getsource(fn)
        src = replace_between(src, '                embeddings, logits = model.forward_with_logits(images, labels)\n',
                              '                scaled_loss = total_loss / config.accum_steps\n',
                              '                embeddings, logits, triplet_loss, ce_loss = _external_official_task(model, images, labels)\n'
                              '                proto_tri_loss = embeddings.new_zeros(())\n'
                              '                total_loss = config.tri_w * triplet_loss + config.ce_w * ce_loss\n')
    else:
        mod = rt.cst;
        name = 'run_transition_fold';
        fn = getattr(mod, name)
        mod.REVIEWER_PLATEAU_EPOCHS = ()
        mod.build_selected_encoder = lambda c, n, dev: create_model(rt, v, n, True).to(dev)

        # Avoid reinitializing pretrained weights or advancing RNG during checkpoint reload.
        def load_selected(path, config, mapping, dev):
            ck = rt.torch.load(path, map_location='cpu', weights_only=False)
            need(ck['train_identity_to_label'] == mapping, 'CST label mapping mismatch')
            model = create_model(rt, v, len(mapping), False);
            model.load_state_dict(ck['model'], strict=True)
            return model.to(dev), ck

        mod.load_model_checkpoint = load_selected
        if not bot: return
        src = inspect.getsource(fn)
        src = replace_between(src, '                embeddings = model.forward_embed_bn(images)\n',
                              '                distill_loss = (\n',
                              '                embeddings, logits, trip_loss, ce_loss = _external_official_task(model, images, labels)\n'
                              '                proto_loss = embeddings.new_zeros(())\n'
                              '                prototype_classification_loss = embeddings.new_zeros(())\n'
                              '                task_loss = config.tri_w * trip_loss + config.ce_w * ce_loss\n')
        anchor = '            meters["acc"].update(0.0, batch_n)'
        need(src.count(anchor) == 1, 'CST accuracy hook changed')
        src = src.replace(anchor,
                          '            meters["acc"].update(float((logits.argmax(dim=1) == labels).float().mean().item()), batch_n)')
    mod.__dict__['_external_official_task'] = lambda m, x, y: official_task(rt, m, x, y)
    code = compile(src, f'<external_loss_hook:{name}>', 'exec');
    exec(code, mod.__dict__)
    need(getattr(mod, name) is not fn, 'Native loss patch failed')
    return sha_text(src)


def sha_text(s): return hashlib.sha256(s.encode()).hexdigest()


def training_records(p, j, rt, cfg):
    roles = rt.roles[str(j['fold'])];
    ids = roles['train'];
    s = j['source']
    api = rt.pst if j['regime'] == 'pst' else rt.cst.baseline
    cur = api.collect_records(Path(p['data']), [s], cfg.train_splits, ids)
    replay = []
    if j['regime'] == 'replay':
        for old in SESSIONS[:SESSIONS.index(s)]: replay.extend(rt.cst.seed_replay_from_source(cfg, old, ids))
    need(len(cur) == (10 if j['regime'] == 'pst' else 5) * len(ids), 'Current image count differs')
    need(len(replay) == (0 if j['regime'] == 'pst' else 4 * len(ids) * SESSIONS.index(s)), 'Replay image count differs')
    need(all(x.identity in ids and x.session == s for x in cur), 'Current records violate roles/sessions')
    need(all(x.identity in ids and SESSIONS.index(x.session) < SESSIONS.index(s) for x in replay),
         'Replay violates roles/sessions')
    rows = [dict(path=Path(x.path).relative_to(p['data']).as_posix(), identity=x.identity, session=x.session,
                 access='current') for x in cur]
    rows.extend(dict(path=Path(x.path).relative_to(p['data']).as_posix(), identity=x.identity, session=x.session,
                     access='replay') for x in replay)
    need(len({x['path'] for x in rows}) == len(rows), 'Duplicate training paths')
    return rows, replay


def design_hash(p): return sha(Path(p['out']) / 'experiment_design.json')


def verify_complete(p, j):
    f = folder(p, j);
    m = readj(f / 'complete.json')
    need(m['job'] == j and m['design_sha256'] == design_hash(p), 'Completion marker belongs to another design')
    for rel, h in m['files'].items(): need(sha(f / rel) == h, f'Completed file changed: {f / rel}')
    return m


def load_checkpoint(p, j, rt, cfg):
    path = folder(p, j) / 'best_checkpoint.pt';
    ck = rt.torch.load(path, map_location='cpu', weights_only=False)
    roles = rt.roles[str(j['fold'])]
    need({k: sorted(map(str, ck[k + '_identities'])) for k in roles} == roles, 'Checkpoint identity roles differ')
    need(ck['train_identity_to_label'] == {i: n for n, i in enumerate(roles['train'])},
         'Checkpoint label mapping differs')
    need(oh(ck['config']) == oh(asdict(cfg)), 'Checkpoint configuration differs')
    need(int(ck['epoch']) >= cfg.min_epochs, 'Invalid selected epoch')
    if j['regime'] == 'replay':
        need(ck['adaptation_session'] == j['source'] and int(ck['fold']) == j['fold'], 'Wrong stage')
    else:
        need(ck['config']['source_session'] == j['source'], 'Wrong PST source')
    m = create_model(rt, j['variant'], len(roles['train']), False);
    m.load_state_dict(ck['model'], strict=True)
    need(all(bool(rt.torch.isfinite(x).all()) for x in m.state_dict().values() if x.is_floating_point()),
         'Nonfinite checkpoint')
    return m.to(rt.device).eval(), ck


def train_worker(p, j):
    rt = runtime(p);
    need(upstream_contract(p) == readj(Path(p['out']) / 'experiment_design.json')['upstream'],
         'Upstream or pretraining changed')
    f = folder(p, j)
    if (f / 'complete.json').exists(): verify_complete(p, j);return
    if f.exists(): f.rename(f.with_name(f.name + f'.incomplete_{time.time_ns()}'))
    f.mkdir(parents=True);
    cfg = native_config(p, j, rt);
    roles = rt.roles[str(j['fold'])];
    s = j['source'];
    v = j['variant']
    rows, replay = training_records(p, j, rt, cfg);
    writec(f / 'training_access.csv', rows);
    writej(f / 'run_config.json', asdict(cfg))
    writej(f / 'identity_roles.json', roles);
    writej(f / 'variant.json', VARIANTS[v])
    hook = install_train_hooks(p, j, rt);
    writej(f / 'loss_hook.json', dict(patched_function_sha256=hook, mode=VARIANTS[v]['loss'],
                                      official_triplet='pre-BN raw Euclidean batch-hard, margin=.3' if VARIANTS[v][
                                                                                                           'loss'] == 'bot' else None))
    if j['regime'] == 'pst':
        path, summary = rt.pst.train_one_fold(cfg, j['fold'], roles['train'], roles['validation'], roles['test'],
                                              rt.ids, f, rt.device)
    else:
        path, _, summary = rt.cst.run_transition_fold(cfg, j['fold'], roles['train'], roles['validation'],
                                                      roles['test'], rt.ids,
                                                      SESSIONS[SESSIONS.index(s) - 1], s, s, (), None, None, replay, f,
                                                      rt.device)
    need(Path(path) == f / 'best_checkpoint.pt', 'Unexpected checkpoint path')
    m, ck = load_checkpoint(p, j, rt, cfg)
    if VARIANTS[v]['loss'] == 'bot':
        hist = readc(f / 'training_history.csv')
        need(any(float(r['ce_loss']) > 0 for r in hist), 'BoT CE did not run')
        # Both history implementations use triplet_loss; ensure a real positive loss at some epoch.
        need(any(float(r['triplet_loss']) > 0 for r in hist), 'BoT triplet loss never positive')
    writej(f / 'model_info.json', dict(params=sum(x.numel() for x in m.parameters()), embedding_dim=VARIANTS[v]['dim'],
                                       stride=VARIANTS[v]['stride'], selected_epoch=int(ck['epoch'])))
    # Native CST saves a final checkpoint too. Only selected checkpoint is required; retain final to avoid deleting research artifacts.
    names = ['best_checkpoint.pt', 'training_history.csv', 'training_summary.json', 'training_access.csv',
             'run_config.json', 'identity_roles.json', 'variant.json', 'loss_hook.json', 'model_info.json']
    if j['regime'] == 'replay': names.append('replay_memory.json')
    writej(f / 'complete.json', dict(job=j, design_sha256=design_hash(p), selected_epoch=int(ck['epoch']),
                                     files={n: sha(f / n) for n in names}))
    print('[FIT COMPLETE]', j['relative'], flush=True)


def audit_model(p, rt, v):
    """Native real-image loader, actual upstream forward/backward, native retrieval.

    This is a throwaway preflight only: no optimizer step, no held-out queries,
    no checkpoint. Uses a four-ID subset of the training fold and two val IDs.
    """
    torch = rt.torch;
    spec = VARIANTS[v];
    torch.manual_seed(42)
    rt.pst.set_seed(42)
    ids = rt.roles['1']['train'][:4];
    vids = rt.roles['1']['validation'][:2]
    j = next(x for x in make_jobs(p) if
             x['variant'] == v and x['regime'] == 'pst' and x['seed'] == 42 and x['fold'] == 1 and x['source'] == 'S03')
    cfg = native_config(p, j, rt)
    tiny = replace(cfg, pk_P=4, num_workers_train=0, num_workers_eval=0)
    loader, mapping = rt.pst.make_train_loader(tiny, ids)
    x, y = next(iter(loader));
    n = x.shape[0]
    need(
        n == 4 * spec['K'] and collections.Counter(y.tolist()) == collections.Counter({i: spec['K'] for i in range(4)}),
        'Native PK sampler cardinality differs')
    need(mapping == {i: k for k, i in enumerate(ids)}, 'Native classifier mapping differs')
    x = x.to(rt.device);
    y = y.to(rt.device);
    model = create_model(rt, v, 4, True).to(rt.device).train()
    with torch.no_grad():
        fmap = model.backbone(x)
    need(tuple(fmap.shape[-2:]) == (128 // spec['stride'],) * 2, f'Wrong feature stride: {v}, {fmap.shape}')
    if spec['loss'] == 'bot':
        e, logits, trip, ce = official_task(rt, model, x, y);
        loss = trip + ce
        need(float(trip) >= 0 and float(ce) > 0, 'Invalid upstream loss')
        loss.backward();
        need(model.core.classifier.weight.grad is not None and float(model.core.classifier.weight.grad.abs().sum()) > 0,
             'Missing CE gradient')
    else:
        e = model.forward_embed_bn(x);
        loss = rt.pst.prototypical_triplet_loss(e, y, margin=1.);
        loss.backward()
    need(bool(torch.isfinite(loss)), f'Nonfinite loss {v}')
    grads = [z.grad for z in model.backbone.parameters() if z.grad is not None]
    need(grads and all(bool(torch.isfinite(g).all()) for g in grads), f'No finite backbone gradient {v}')
    if spec['loss'] == 'bot': need(any(float(g.abs().sum()) > 0 for g in grads), f'Zero BoT backbone gradient {v}')
    model.eval()
    with torch.no_grad():
        e = model.forward_embed_bn(x);
        need(e.shape == (n, spec['dim']) and bool(
            torch.allclose(e.norm(dim=1), torch.ones(n, device=rt.device), atol=1e-4)), f'Invalid embedding {v}')
        if spec['head'] == 'official': need(bool(torch.allclose(e, rt.F.normalize(model.core(x), dim=1), atol=1e-6)),
                                            'Official forward mismatch')
        g = embed(rt, rt.pst, cfg, model, 'S03', 'pool', vids);
        q = embed(rt, rt.pst, cfg, model, 'S03', 'support', vids)
        retrieval, _, _ = retrieve(rt, rt.pst, cfg, g, q, j, 'S03', 'audit_validation')
    # Verify the original replay loader with the same four historical IDs.
    cj = next(x for x in make_jobs(p) if
              x['variant'] == v and x['regime'] == 'replay' and x['seed'] == 42 and x['fold'] == 1 and x[
                  'source'] == 'S04')
    cc = replace(native_config(p, cj, rt), pk_P=4, num_workers_train=0, num_workers_eval=0)
    replay = rt.cst.seed_replay_from_source(cc, 'S03', ids)
    cl, cm = rt.cst.make_train_loader(cc, 'S04', ids, replay)
    cx, cy = next(iter(cl));
    need(cx.shape[0] == 4 * spec['K'] and collections.Counter(cy.tolist()) == collections.Counter(
        {i: spec['K'] for i in range(4)}), 'Replay PK cardinality differs')
    need(len(replay) == 16 and len(cl.dataset) == 36 and cm == mapping, 'Replay loader image count or labels differ')
    rec = dict(variant=v, feature_map=list(fmap.shape), embedding=list(e.shape), loss=float(loss.detach()),
               parameters=sum(q.numel() for q in model.parameters()), native_real_image_batch=n,
               real_replay_batch=int(cx.shape[0]), audit_validation_map5=float(retrieval['image_map5']))
    del model, grads, x, y, e, fmap, g, q, loader, cl, cx, cy;
    torch.cuda.empty_cache();
    return rec


def build_design(p, rt):
    return dict(version=VERSION, script_sha256=sha(__file__), native_hashes=CONTRACT['source_hashes'],
                data_digest=CONTRACT['dataset_digest'], roles_hash=CONTRACT['roles_hash'],
                upstream=upstream_contract(p), runtime=rt.runtime, variants={v: VARIANTS[v] for v in p['variants']},
                profile=p['profile'], seeds=list(SEEDS), folds=list(FOLDS),
                data_root=p['data'], train_workers=p['workers'], eval_workers=0, device=p['device'],
                cache_gib=p['cache_gib'], jobs=make_jobs(p),
                reference_provenance=REFERENCE_PROVENANCE, notes=CAUTION,
                selection='same-session native checkpoint rule; strict temporal validation recorded, no architecture reselection; immutable lock before test')


def prepare(p):
    out = Path(p['out']);
    roles, ids = verify_native(p);
    upstream_contract(p)
    rt = runtime(p);
    d = build_design(p, rt)
    path = out / 'experiment_design.json'
    if path.exists():
        need(readj(path) == d,
             'Experiment design changed. Restore exact settings or use a new external_reid_* output directory.')
    else:
        verify_data(p, ids);
        writej(out / 'identity_roles.json', roles);
        writec(out / 'run_plan.csv', make_jobs(p));
        writej(path, d)
    # Rehash the dataset at each coordinator invocation, not merely on initial setup.
    if (out / 'audit/dataset_manifest.csv').exists():
        # Initial call already verified; subsequent calls verify actual bytes.
        if (out / 'audit/preflight.json').exists(): verify_data(p, ids)
    else:
        verify_data(p, ids)
    audit = out / 'audit/preflight.json'
    if not audit.exists():
        need(gpu_free(p) >= p['min_free_gib'],
             'Insufficient GPU memory for preflight; wait for the plateau run or choose another GPU')
        reports = [audit_model(p, rt, v) for v in p['variants']]
        # Compile and verify both source-hook paths before any expensive training.
        for reg in ('pst', 'replay'):
            mod = rt.pst if reg == 'pst' else rt.cst
            name = 'train_one_fold' if reg == 'pst' else 'run_transition_fold'
            old = getattr(mod, name);
            j = next(x for x in make_jobs(p) if x['regime'] == reg and VARIANTS[x['variant']]['loss'] == 'bot')
            hook = install_train_hooks(p, j, rt);
            setattr(mod, name, old)
            need(bool(hook), 'Missing official loss hook')
        writej(audit, dict(status='PASS', design_sha256=design_hash(p), models=reports))
    else:
        need(readj(audit)['design_sha256'] == design_hash(p) and readj(audit)['status'] == 'PASS',
             'Preflight design changed')
    return rt


def gpu_free(p):
    import torch
    with torch.cuda.device(p['device']): return torch.cuda.mem_get_info()[0] / 2 ** 30


def run_training(p):
    out = Path(p['out']);
    jobs = make_jobs(p);
    q = collections.deque();
    done = 0
    for j in jobs:
        if (folder(p, j) / 'complete.json').exists():
            verify_complete(p, j);done += 1
        else:
            q.append(j)
    cap = min(p['jobs'], max(1, (os.cpu_count() or 2) // max(2, p['workers'] + 1)));
    active = [];
    last = 0;
    blocked = None;
    retries = collections.Counter();
    next_start = 0
    print(f'[TRAIN] {done}/{len(jobs)} completed, concurrency cap={cap}', flush=True)
    try:
        while q or active:
            for proc, j, log, handle in active[:]:
                code = proc.poll()
                if code is None: continue
                active.remove((proc, j, log, handle));
                handle.close()
                if code:
                    msg = log.read_text(errors='replace')[-10000:]
                    if any(x in msg.lower() for x in
                           ('cuda out of memory', 'outofmemoryerror', 'cudnn_status_alloc_failed')) and cap > 1 and \
                            retries[j['relative']] < 2:
                        retries[j['relative']] += 1;
                        cap = max(1, cap - 1);
                        q.appendleft(j);
                        next_start = time.monotonic() + 3
                        print(f'[OOM RETRY] {j["relative"]}; reducing concurrency to {cap}', flush=True);
                        continue
                    raise RuntimeError(f'Worker failed {j["relative"]}; log={log}\n{msg}')
                verify_complete(p, j);
                done += 1;
                print(f'[COMPLETE] {done}/{len(jobs)} {j["relative"]}', flush=True)
            if q and len(active) < cap and time.monotonic() >= next_start:
                free = gpu_free(p)
                if free >= p['min_free_gib']:
                    blocked = None;
                    j = q.popleft();
                    tag = j['relative'].replace('/', '__');
                    spec = out / 'worker_specs' / f'{tag}.json';
                    log = out / 'logs' / f'{tag}.log'
                    writej(spec, dict(settings=p, job=j, design_sha256=design_hash(p)));
                    log.parent.mkdir(parents=True, exist_ok=True)
                    handle = log.open('a', encoding='utf-8');
                    proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', str(spec)],
                                            cwd=p['root'], stdout=handle, stderr=subprocess.STDOUT,
                                            start_new_session=True)
                    active.append((proc, j, log, handle));
                    next_start = time.monotonic() + 2;
                    print(f'[START] {j["relative"]} PID={proc.pid}', flush=True)
                elif not active:
                    if blocked is None: blocked = time.monotonic()
                    need(time.monotonic() - blocked < 120,
                         f'Insufficient free GPU memory ({free:.1f} GiB). Plateau/other experiment may be using the GPU. Resume later or use another GPU.')
            if time.monotonic() - last >= 15:
                states = []
                for _, j, log, _ in active:
                    hist = folder(p, j) / 'training_history.csv';
                    epoch = 'starting'
                    try:
                        epoch = readc(hist)[-1]['epoch']
                    except (FileNotFoundError, IndexError, KeyError, OSError):
                        pass
                    states.append(dict(job=j['relative'], epoch=epoch, log=str(log)))
                writej(out / 'progress.json',
                       dict(completed=done, total=len(jobs), active=states, queued=len(q), concurrency_cap=cap,
                            free_gpu_gib=gpu_free(p)))
                print(
                    f'[PROGRESS] {done}/{len(jobs)} | active {len(active)} | queued {len(q)} | free VRAM {gpu_free(p):.1f} GiB',
                    flush=True);
                last = time.monotonic()
            if q or active: time.sleep(1)
    finally:
        for proc, _, _, handle in active:
            if proc.poll() is None:
                with contextlib.suppress(ProcessLookupError): os.killpg(proc.pid, signal.SIGTERM)
            handle.close()
        for proc, _, _, _ in active:
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)


def embed(rt, api, cfg, m, s, split, ids):
    loader = api.make_eval_loader(cfg, s, split, ids, max_images_per_identity=5)
    e = api.collect_embeddings(m, loader, rt.device, cfg)
    need(collections.Counter(e.identities) == collections.Counter({i: 5 for i in ids}),
         f'Five-shot cardinality differs: {s}/{split}')
    need(bool(rt.torch.isfinite(e.embeddings).all()), 'Nonfinite retrieval embeddings');
    return e


def retrieve(rt, api, cfg, g, q, j, t, phase):
    kw = {}
    if api is rt.pst: kw = dict(trajectory_remove_outliers=cfg.trajectory_remove_outliers,
                                trajectory_min_frames_for_removal=cfg.trajectory_min_frames_for_removal)
    m, qr, ir = api.evaluate_reid(g, q, j['fold'], phase, j['source'], t, cfg.top_k, **kw);
    d = asdict(m)
    need(all(math.isfinite(float(d[k])) and 0 <= float(d[k]) <= 1 for k in METRICS), 'Invalid metric')
    need(abs(d['image_mapr'] - d['image_map5']) < 1e-6, 'Five-shot AP definition mismatch')
    return d, qr, ir


def eval_dir(p, j, phase): return folder(p, j) / phase


def eval_key(p, j, phase):
    marker = verify_complete(p, j)
    return dict(job=j, phase=phase, design_sha256=design_hash(p),
                checkpoint_sha256=marker['files']['best_checkpoint.pt'],
                lock_sha256=sha(Path(p['out']) / 'selection_lock.json') if phase == 'test' else None)


def check_eval_rows(rows, j, phase, roles):
    expected = {(s, sc) for s in targets(j) for sc in (('validation',) if phase == 'validation' else ('full_test',))}
    if phase == 'validation': expected.add((j['source'], 'train_validation'))
    need(len(rows) == len(expected) and {(r['query_session'], r['gallery_scope']) for r in rows} == expected,
         'Missing or duplicate evaluations')
    qn = len(roles[str(j['fold'])]['validation' if phase == 'validation' else 'test'])
    for r in rows:
        need(r['variant'] == j['variant'] and r['regime'] == j['regime'] and int(r['fold']) == j['fold'] and int(
            r['seed']) == j['seed'] and r['source_session'] == j['source'], 'Wrong evaluation job')
        gn = 311 if phase == 'test' else qn if r['gallery_scope'] == 'validation' else len(
            roles[str(j['fold'])]['train']) + qn
        need(int(r['n_gallery_identities']) == gn and int(r['n_query_identities']) == qn and int(
            r['num_queries']) == 5 * qn, 'Evaluation cardinality mismatch')
        need(all(math.isfinite(float(r[k])) and 0 <= float(r[k]) <= 1 for k in METRICS),
             'Nonfinite/out-of-range metric')


def get_cached_eval(p, j, phase, roles):
    d = eval_dir(p, j, phase);
    m = readj(d / 'complete.json');
    need(m['key'] == eval_key(p, j, phase), 'Evaluation lock/checkpoint differs')
    for rel, h in m['files'].items(): need(sha(d / rel) == h, f'Evaluation file changed: {d / rel}')
    rows = readc(d / 'raw.csv');
    check_eval_rows(rows, j, phase, roles);
    return rows


def evaluate(p, j, phase, rt):
    d = eval_dir(p, j, phase)
    if (d / 'complete.json').exists(): return get_cached_eval(p, j, phase, rt.roles)
    if phase == 'test': need((Path(p['out']) / 'selection_lock.json').is_file(), 'No frozen validation lock')
    cfg = native_config(p, j, rt);
    rt.pst.set_seed(j['seed'] + j['fold']);
    rt.torch.backends.cudnn.benchmark = False
    m, ck = load_checkpoint(p, j, rt, cfg);
    roles = rt.roles[str(j['fold'])];
    api = rt.pst if j['regime'] == 'pst' else rt.cst.baseline
    s = j['source'];
    qids = roles['validation' if phase == 'validation' else 'test'];
    rows = [];
    queries = [];
    individuals = []
    with rt.torch.inference_mode():
        if phase == 'validation':
            g0 = embed(rt, api, cfg, m, s, 'pool', sorted(roles['train'] + roles['validation']));
            q0 = embed(rt, api, cfg, m, s, 'support', qids)
            same, _, _ = retrieve(rt, api, cfg, g0, q0, j, s, 'same_session_check')
            diff = {k: 100 * (same[k] - float(ck['validation_metrics'][k])) for k in METRICS}
            need(all(abs(v) <= .2 for v in diff.values()), f'Same-session checkpoint reproduction failed {j}: {diff}')
            rows.append(dict(regime=j['regime'], variant=j['variant'], seed=j['seed'], fold=j['fold'], source_session=s,
                             query_session=s, gallery_scope='train_validation', selected_epoch=int(ck['epoch']),
                             elapsed_days=0, horizon=0, n_gallery_identities=len(set(g0.identities)),
                             n_query_identities=len(qids), **same))
            del g0, q0
        gids = qids if phase == 'validation' else rt.ids;
        g = embed(rt, api, cfg, m, s, 'pool', gids)
        for t in targets(j):
            q = embed(rt, api, cfg, m, t, 'support', qids);
            res, qr, ir = retrieve(rt, api, cfg, g, q, j, t, phase)
            meta = dict(regime=j['regime'], variant=j['variant'], seed=j['seed'], fold=j['fold'], source_session=s,
                        query_session=t, gallery_scope='validation' if phase == 'validation' else 'full_test',
                        selected_epoch=int(ck['epoch']), elapsed_days=DAYS[t] - DAYS[s],
                        horizon=SESSIONS.index(t) - SESSIONS.index(s), n_gallery_identities=len(gids),
                        n_query_identities=len(qids))
            rows.append(dict(**meta, **res))
            if phase == 'test': queries.extend({**r, **meta} for r in qr);individuals.extend({**r, **meta} for r in ir)
    check_eval_rows(rows, j, phase, rt.roles);
    writec(d / 'raw.csv', rows);
    names = ['raw.csv']
    if phase == 'test': writec(d / 'query_results.csv', queries);writec(d / 'identity_results.csv',
                                                                        individuals);names += ['query_results.csv',
                                                                                               'identity_results.csv']
    writej(d / 'complete.json', dict(key=eval_key(p, j, phase), files={n: sha(d / n) for n in names}));
    del m, ck;
    rt.torch.cuda.empty_cache()
    return rows


def lock_validation(p, rt):
    out = Path(p['out']);
    marks = {};
    rows = []
    for j in make_jobs(p):
        rows.extend(get_cached_eval(p, j, 'validation', rt.roles));
        f = folder(p, j)
        marks[j['relative']] = dict(training_marker=sha(f / 'complete.json'),
                                    validation_marker=sha(f / 'validation/complete.json'))
    raw = out / 'reports/validation/raw.csv'
    if (out / 'selection_lock.json').exists():
        existing = readc(raw);
        cols = list(existing[0]);
        need(oh([{k: str(r.get(k, '')) for k in cols} for r in rows]) == oh(existing),
             'Validation rows differ from existing lock')
    else:
        writec(raw, rows)
    lock = dict(design_sha256=design_hash(p), validation_sha256=sha(out / 'reports/validation/raw.csv'),
                all_candidates_frozen=True,
                selection='Every predeclared method retained. No test ranking or best baseline selection.', jobs=marks)
    path = out / 'selection_lock.json'
    if path.exists():
        need(readj(path) == lock, 'Validation lock differs')
    else:
        writej(path, lock)
    idx = row_index([r for r in rows if r['gallery_scope'] == 'validation']);
    summary = []
    for reg, v in sorted({k[:2] for k in idx}):
        pairs = PST_PAIRS if reg == 'pst' else ADAPT_PAIRS
        for m in METRICS:
            groups = [('pair_mean', pairs, False), ('horizon_balanced', pairs, True)]
            groups.extend(
                (f'horizon_{h}', tuple((s, t) for s, t in pairs if SESSIONS.index(t) - SESSIONS.index(s) == h), False)
                for h in sorted({SESSIONS.index(t) - SESSIONS.index(s) for s, t in pairs}))
            for k, sub, bal in groups:
                vals = fold_values(idx, (reg, v), m, sub, bal)
                summary.append(
                    dict(regime=reg, variant=v, metric=m, aggregation=k, n_pairs=len(sub), mean_percent=mean(vals),
                         sd_across_folds_pp=st.stdev(vals)))
    writec(out / 'reports/validation/summary.csv', summary)
    print('[LOCK] All checkpoints and strict validation rows frozen; no future held-out test queries used.', flush=True)


def verify_lock(p):
    out = Path(p['out']);
    lock = readj(out / 'selection_lock.json')
    need(lock['design_sha256'] == design_hash(p) and lock['validation_sha256'] == sha(
        out / 'reports/validation/raw.csv'), 'Design or validation lock changed')
    need(set(lock['jobs']) == {j['relative'] for j in make_jobs(p)}, 'Incomplete lock')
    for j in make_jobs(p):
        f = folder(p, j);
        verify_complete(p, j);
        m = lock['jobs'][j['relative']]
        need(m['training_marker'] == sha(f / 'complete.json') and m['validation_marker'] == sha(
            f / 'validation/complete.json'), 'Checkpoint/validation changed after lock')
        vm = readj(f / 'validation/complete.json')
        for name, h in vm['files'].items(): need(sha(f / 'validation' / name) == h,
                                                 'Validation results changed after lock')
    return lock


def run_eval(p, rt, phase):
    if phase == 'test': verify_lock(p)
    rows = [];
    jobs = make_jobs(p)
    for i, j in enumerate(jobs, 1):
        rows.extend(evaluate(p, j, phase, rt));
        print(f'[{phase.upper()}] {i}/{len(jobs)} {j["relative"]}', flush=True)
    if phase == 'validation':
        lock_validation(p, rt)
    else:
        raw = Path(p['out']) / 'reports/test/raw.csv'
        if (Path(p['out']) / 'TEST_COMPLETE.json').exists():
            existing = readc(raw);
            cols = list(existing[0]);
            need(oh([{k: str(r.get(k, '')) for k in cols} for r in rows]) == oh(existing),
                 'Test rows differ from existing report')
        else:
            writec(raw, rows)
        writej(Path(p['out']) / 'TEST_COMPLETE.json', dict(lock_sha256=sha(Path(p['out']) / 'selection_lock.json'),
                                                           test_raw_sha256=sha(
                                                               Path(p['out']) / 'reports/test/raw.csv')))


def reference_rows():
    # Archived completed results are unpacked ONLY for reporting after the new tests are locked.
    b = gzip.decompress(base64.b64decode(REFERENCE_TEST_B64))
    need(hashlib.sha256(b).hexdigest() == REFERENCE_PROVENANCE['embedded_subset_sha256'], 'Reference subset altered')
    rows = list(csv.DictReader(io.StringIO(b.decode())))
    for r in rows:
        if r['variant'] in ('fishencoder_joint_all', 'fishencoder_fresh_only'): r['regime'] = 'control'
    return rows


def row_index(rows):
    idx = {}
    for r in rows:
        if r['source_session'] == r['query_session']: continue
        key = (r['regime'], r['variant'], int(r['seed']), int(r['fold']), r['source_session'], r['query_session'])
        need(key not in idx, f'Duplicate evaluation {key}')
        need(key[2] in SEEDS and key[3] in FOLDS and (key[4], key[5]) in PST_PAIRS, 'Unexpected result key')
        need(all(math.isfinite(float(r[k])) and 0 <= float(r[k]) <= 1 for k in METRICS), 'Invalid metric')
        idx[key] = r
    return idx


def mean(xs): return st.mean(list(xs))


def fold_values(idx, method, metric, pairs, balanced, seed_subset=SEEDS):
    reg, v = method;
    values = []
    for f in FOLDS:
        pm = {(s, t): mean(float(idx[(reg, v, z, f, s, t)][metric]) * 100 for z in seed_subset) for s, t in pairs}
        if balanced:
            by = collections.defaultdict(list)
            for (s, t), val in pm.items(): by[SESSIONS.index(t) - SESSIONS.index(s)].append(val)
            values.append(mean(mean(x) for x in by.values()))
        else:
            values.append(mean(pm.values()))
    return values


def paired(a, b):
    d = [x - y for x, y in zip(a, b)];
    m = mean(d);
    sd = st.stdev(d);
    half = T975_DF4 * sd / math.sqrt(5)
    return dict(delta_pp=m, sd_delta_pp=sd, ci95_low_pp=m - half, ci95_high_pp=m + half,
                positive_folds=sum(x > 0 for x in d), negative_folds=sum(x < 0 for x in d),
                zero_folds=sum(x == 0 for x in d)), d


def reporting(p, rows, include_refs=True):
    out = Path(p['out']);
    roles = readj(out / 'identity_roles.json')
    if include_refs: rows = list(rows) + reference_rows()
    for r in rows:
        if r['source_session'] == r['query_session']: continue
        need(int(r['n_gallery_identities']) == 311 and int(r['n_query_identities']) == len(
            roles[str(r['fold'])]['test']) and int(r['num_queries']) == 5 * len(roles[str(r['fold'])]['test']),
             'Reference/test cardinalities differ')
    idx = row_index(rows);
    methods = sorted({k[:2] for k in idx});
    summary = [];
    perfold = [];
    perseed = [];
    pairs_out = [];
    contrasts = [];
    deltas = [];
    seedfold = []
    # Compare PST on all 10 pairs and on the identical 6-pair adaptation subset; replay on 6 pairs.
    groups = {'PST_all10': PST_PAIRS, 'matched6': ADAPT_PAIRS}
    for group, pp in groups.items():
        mm = [m for m in methods if group != 'PST_all10' or m[0] == 'pst']
        for method in mm:
            reg, v = method
            for metric in METRICS:
                for scheme, balanced in [('pair_mean', False), ('horizon_balanced', True)]:
                    vals = fold_values(idx, method, metric, pp, balanced)
                    meta = dict(group=group, regime=reg, variant=v, metric=metric, aggregation=scheme, n_pairs=len(pp),
                                n_seeds=3, n_folds=5)
                    summary.append({**meta, 'mean_percent': mean(vals), 'sd_across_folds_pp': st.stdev(vals)})
                    perfold.extend({**meta, 'fold': f, 'value_percent': x} for f, x in zip(FOLDS, vals))
                    for z in SEEDS:
                        sv = fold_values(idx, method, metric, pp, balanced, (z,));
                        perseed.append(
                            {**meta, 'seed': z, 'mean_percent': mean(sv), 'sd_across_folds_pp': st.stdev(sv)})
                        seedfold.extend({**meta, 'seed': z, 'fold': f, 'value_percent': x} for f, x in zip(FOLDS, sv))
                for s, t in pp:
                    vals = fold_values(idx, method, metric, ((s, t),), False);
                    pairs_out.append(
                        dict(group=group, regime=reg, variant=v, metric=metric, source_session=s, query_session=t,
                             horizon=SESSIONS.index(t) - SESSIONS.index(s), elapsed_days=DAYS[t] - DAYS[s],
                             mean_percent=mean(vals), sd_across_folds_pp=st.stdev(vals)))
                for h in sorted({SESSIONS.index(t) - SESSIONS.index(s) for s, t in pp}):
                    sub = tuple((s, t) for s, t in pp if SESSIONS.index(t) - SESSIONS.index(s) == h)
                    vals = fold_values(idx, method, metric, sub, False);
                    summary.append(dict(group=group, regime=reg, variant=v, metric=metric, aggregation=f'horizon_{h}',
                                        n_pairs=len(sub), n_seeds=3, n_folds=5, mean_percent=mean(vals),
                                        sd_across_folds_pp=st.stdev(vals)))
        # Pre-specified comparisons: same-regime FishEncoder reference vs every external model;
        # adaptation vs same architecture PST; both archived KD variants vs replay controls.
        comparisons = []
        for m in mm:
            if m[1] in VARIANTS:
                ref = ('pst', 'fishencoder_pst') if m[0] == 'pst' else ('replay', 'fishencoder_replay')
                if ref in mm: comparisons.append((ref, m))
                if group == 'matched6' and m[0] == 'replay':
                    if ('pst', m[1]) in mm: comparisons.append((m, ('pst', m[1])))
                    for kd in ('fishencoder_replay_restricted_kd', 'fishencoder_validation_winner_kd'):
                        if ('replay', kd) in mm: comparisons.append((('replay', kd), m))
        for reg in ('pst', 'replay'):
            for left, right in [('resnet50_s16_proto', 'bot_resnet50_k2'), ('bot_resnet50_k4', 'bot_resnet50_k2'),
                                ('resnet50_s8_matched', 'resnet50_s16_proto'),
                                ('resnet50_s16_matched', 'resnet50_s16_proto'),
                                ('resnet50_s8_matched', 'resnet50_s16_matched')]:
                if (reg, left) in mm and (reg, right) in mm: comparisons.append(((reg, left), (reg, right)))
        for left, right in dict.fromkeys(comparisons):
            for metric in METRICS:
                subgroups = [('pair_mean', pp, False), ('horizon_balanced', pp, True)]
                subgroups.extend(
                    (f'horizon_{h}', tuple((s, t) for s, t in pp if SESSIONS.index(t) - SESSIONS.index(s) == h), False)
                    for h in sorted({SESSIONS.index(t) - SESSIONS.index(s) for s, t in pp}))
                subgroups.extend((f'{s}_to_{t}', ((s, t),), False) for s, t in pp)
                for scheme, sub, bal in subgroups:
                    a = fold_values(idx, left, metric, sub, bal);
                    b = fold_values(idx, right, metric, sub, bal);
                    result, d = paired(a, b)
                    meta = dict(group=group, aggregation=scheme, metric=metric, left_regime=left[0],
                                left_variant=left[1], right_regime=right[0], right_variant=right[1], n_pairs=len(sub),
                                n_folds=5, n_seeds=3)
                    contrasts.append({**meta, **result});
                    deltas.extend({**meta, 'fold': f, 'delta_pp': x} for f, x in zip(FOLDS, d))
    rdir = out / 'reports/comparison';
    writec(rdir / 'raw_with_references.csv', rows);
    writec(rdir / 'summary.csv', summary);
    writec(rdir / 'by_fold.csv', perfold);
    writec(rdir / 'by_seed.csv', perseed);
    writec(rdir / 'by_seed_fold.csv', seedfold);
    writec(rdir / 'by_pair.csv', pairs_out);
    writec(rdir / 'paired_contrasts.csv', contrasts);
    writec(rdir / 'paired_differences_by_fold.csv', deltas)
    md = ['# External ReID comparison', '', CAUTION, '',
          'All values are mAP@5 percent, mean � sample SD across five folds (three seeds averaged within fold).', '']
    for group in groups:
        md.extend([f'## {group}', '', '| Regime / method | H1 | H2 | H3 | H4 | Horizon-balanced | Pair mean |',
                   '|---|---:|---:|---:|---:|---:|---:|'])
        ss = [r for r in summary if r['group'] == group and r['metric'] == 'image_map5'];
        lookup = {(r['regime'], r['variant'], r['aggregation']): r for r in ss}
        for reg, v in sorted({(r['regime'], r['variant']) for r in ss}):
            cells = []
            for k in ('horizon_1', 'horizon_2', 'horizon_3', 'horizon_4', 'horizon_balanced', 'pair_mean'):
                x = lookup.get((reg, v, k));
                cells.append(f'{x["mean_percent"]:.2f} � {x["sd_across_folds_pp"]:.2f}' if x else '')
            md.append('| ' + reg + ' / ' + v + ' | ' + ' | '.join(cells) + ' |')
        md.append('')
    (rdir / 'SUMMARY.md').write_text('\n'.join(md) + '\n', encoding='utf-8');
    print('\n'.join(md), flush=True)


def report(p):
    out = Path(p['out']);
    verify_lock(p);
    m = readj(out / 'TEST_COMPLETE.json');
    raw = out / 'reports/test/raw.csv'
    need(m['lock_sha256'] == sha(out / 'selection_lock.json') and m['test_raw_sha256'] == sha(raw),
         'Test report or lock changed')
    roles = readj(out / 'identity_roles.json');
    rows = []
    for j in make_jobs(p): rows.extend(get_cached_eval(p, j, 'test', roles))
    # The PST and CST APIs have different auxiliary metric columns. Normalize
    # the union of columns exactly as the combined CSV writer does.
    combined = readc(raw);
    cols = list(combined[0]);
    normalized = [{k: str(r.get(k, '')) for k in cols} for r in rows]
    need(oh(normalized) == oh(combined), 'Combined test rows differ')
    reporting(p, rows)


def export(p):
    report(p);
    out = Path(p['out']);
    dest = out / 'external_reid_three_seeds_results.zip';
    tmp = dest.with_suffix('.tmp')
    with zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for name in ('experiment_design.json', 'identity_roles.json', 'selection_lock.json', 'TEST_COMPLETE.json',
                     'run_plan.csv'):
            z.write(out / name, name)
        for sub in ('audit', 'reports'):
            for f in sorted((out / sub).rglob('*')):
                if f.is_file(): z.write(f, f.relative_to(out).as_posix())
        for j in make_jobs(p):
            f = folder(p, j)
            for n in ('complete.json', 'run_config.json', 'training_access.csv', 'identity_roles.json',
                      'training_history.csv', 'training_summary.json', 'model_info.json', 'loss_hook.json',
                      'variant.json', 'replay_memory.json'):
                if (f / n).is_file(): z.write(f / n, (f / n).relative_to(out).as_posix())
            for ph in ('validation', 'test'):
                for x in (f / ph).glob('*'):
                    if x.is_file(): z.write(x, x.relative_to(out).as_posix())
        z.write(__file__, 'code/' + Path(__file__).name)
    tmp.replace(dest);
    print('[EXPORT]', dest, flush=True)


@contextlib.contextmanager
def exclusive(out):
    import fcntl
    out = Path(out);
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.coordinator.lock').open('w') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another coordinator is using this output directory')
        yield


def self_test():
    import tempfile
    need(len(PST_PAIRS) == 10 and len(ADAPT_PAIRS) == 6, 'Pair counts')
    need(len(make_jobs({'variants': list(PROFILES['core'])})) == 420, 'Core run count')
    need(len(make_jobs({'variants': list(PROFILES['full'])})) == 525, 'Full run count')
    need(abs(paired([90] * 5, [85] * 5)[0]['delta_pp'] - 5) < 1e-12, 'Paired CI')
    rr = reference_rows();
    idx = row_index(rr)
    for reg, v in {k[:2] for k in idx}:
        pairs = PST_PAIRS if reg == 'pst' else ADAPT_PAIRS
        for m in METRICS: need(len(fold_values(idx, (reg, v), m, pairs, True)) == 5, 'Reference grid incomplete')
    # Verify both patch anchor ranges against the hash-locked source if available.
    native = ROOT / 'src' / f'{NATIVE_PST}.py'
    if native.is_file(): verify_native(dict(root=str(ROOT)))
    # Synthetic horizon imbalance: 4,3,2,1 pairs with performance by horizon.
    synth = {}
    for z, f, (s, t) in itertools.product(SEEDS, FOLDS, PST_PAIRS):
        h = SESSIONS.index(t) - SESSIONS.index(s);
        synth[('pst', 'x', z, f, s, t)] = {m: h / 10 for m in METRICS}
    need(abs(mean(fold_values(synth, ('pst', 'x'), 'image_map5', PST_PAIRS, True)) - 25) < 1e-12, 'HBM calculation')
    need(abs(mean(fold_values(synth, ('pst', 'x'), 'image_map5', PST_PAIRS, False)) - 20) < 1e-12,
         'Pair mean calculation')
    print(
        '[SELF-TEST PASS] Job counts, exact archive reference grid, horizon aggregation, paired CI. GPU model smoke test requires --mode audit.')


def parse_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('--mode',
                   choices=('plan', 'setup', 'audit', 'train_validate', 'test', 'all', 'report', 'export', 'self-test'),
                   default=MODE)
    a.add_argument('--root', default=str(ROOT));
    a.add_argument('--data-root');
    a.add_argument('--out');
    a.add_argument('--upstream');
    a.add_argument('--weights');
    a.add_argument('--upstream-commit')
    a.add_argument('--device', default='cuda:0');
    a.add_argument('--jobs', type=int, default=3);
    a.add_argument('--workers', type=int, default=2);
    a.add_argument('--cache-gib', type=float, default=1.0);
    a.add_argument('--min-free-gib', type=float, default=8.)
    a.add_argument('--profile', choices=tuple(PROFILES), default='core');
    a.add_argument('--allow-runtime-difference', action='store_true');
    a.add_argument('--worker', help=argparse.SUPPRESS)
    return a.parse_args()


def main():
    a = parse_args()
    if a.worker:
        spec = readj(a.worker);
        p = spec['settings'];
        need(spec['design_sha256'] == design_hash(p), 'Worker design mismatch');
        train_worker(p, spec['job']);
        return
    if a.mode == 'self-test': self_test();return
    p = args_to_settings(a)
    if a.mode == 'plan': print_plan(p);return
    if a.mode == 'setup': setup(p);return
    with exclusive(p['out']):
        if a.mode == 'report': report(p);return
        if a.mode == 'export': export(p);return
        rt = prepare(p)
        if a.mode == 'audit': print(
            '[AUDIT PASS] Native source, dataset, upstream, CUDA and model/gradient checks. No fit or held-out test.');return
        if a.mode in ('train_validate', 'all'):
            # Keep one coordinator runtime: no duplicate eval-cache wrappers.
            # Workers are isolated processes; all actual training is in workers.
            import gc;
            gc.collect();
            rt.torch.cuda.empty_cache()
            run_training(p);
            run_eval(p, rt, 'validation')
        if a.mode in ('test', 'all'):
            run_eval(p, rt, 'test');
            report(p);
            export(p)


# Embedded archive provenance and reference rows are appended below.

CONTRACT = {
    'source_hashes': {'reviewer_eval_cache.py': '1912830e7258f31be6dedf56e2475c0b3f2f275fb08052158b26d6b5b9b5b47a',
                      'reviewer_reference.json': 'e6818c58f3c970851aa36e670bdddf884165a273e07916fe0d3e9db227a440f7',
                      'reviewer_s8.py': 'f572b3c7e4e140df78f8916f186266eb566fd27452e0be4dd86113e77b52110e',
                      'src/__init__.py': 'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
                      'src/augmentations.py': '0df74069e8cba1bdcbfcfd34cefd55de0262eb68c75d8337b46c5c8590a73ac8',
                      'src/causal_identity_disjoint_temporal_cv_rankme.py': 'bac538b9769dd677a6f43cba6bf1cb1c8f7807b96d612bcc2f7b052b44b66ce4',
                      'src/data.py': '7baa5ff5830323b6efdf51381f8dd15206757382db071c1e3991fd94b49399c8',
                      'src/encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py': '5dd59cae9b2285cf9865665ac09ec28cb648c01f4e42bcc2fb8d8b57bd75622f',
                      'src/losses.py': 'ec680a90b99b6aa3bbcac7dc4c6b4c3f80a7bbdac784e5b60c7e0a2c7952896c',
                      'src/main_baseline_identity_disjoint_temporal_cv_V6_full_gallery_test_valid_all.py': 'fc71cbd45922f569d45314485421fb926de42e81023d2845058f87417fd24245',
                      'src/main_continual_identity_disjoint_temporal_cv_sixway_ablation_rerun.py': 'e6414043ad9c5f507802c501f03c0928b5b43f930fe0bdd39e04ab4c722d933a',
                      'src/model.py': '7d072c7959b72746376ef5222335401f431222d8395fa18c7673d200de33d285',
                      'src/run_cst_sixway_ablation_identity_disjoint_temporal_cv_rerun.py': 'a58bda76907c5640065cc1836de7afae88d3f9ce4eb35fb1658b5831d85b65fb',
                      'src/samplers.py': '850430e5dd299a4029a5bd37d426568a54dac1e26e60a5cab3f0f8f365c97ed7',
                      'src/utils.py': 'c7259998d7a7cb765e9c799f874364554c72c5b6b85ce83c7f3a22b23e9b97ef'},
    'dataset_digest': '22bfe536ff3264c882e7c9c97a648d29c52449354ff69b232c1b0ebef369dbbf', 'dataset_images': 15550,
    'roles_hash': '131a82ca9914dcc1db1b7f00fb1fbc551d35136a0673e342ef9630bb40747e4e',
    'versions': {'numpy': '2.4.6', 'opencv': '5.0.0', 'pillow': '11.1.0', 'timm': '1.0.15', 'torch': '2.5.1+cu121',
                 'torchvision': '0.20.1+cu121'}, 'device_name': 'NVIDIA A100 80GB PCIe'}
REFERENCE_PROVENANCE = {
    'encoder_three_seed_complete_results.zip:reports/test/raw.csv': '09411d0c943c7c320d30f6f4f0a6a0961736fa028a405e58985dd52f75894259',
    'study8_test_results.zip:reports/test_with_archived_context/raw.csv': 'b254a47ef46f5049bfc1422280c6ed0007d38462db6fb53f0af20f9437d5aef9',
    'embedded_subset_sha256': '35244fa869a2ad84a719ab07ab070824cde5745287b6683de99556cbac1e68f4', 'reference_rows': 600,
    'encoder_validation_winner': 's8_mixstyle_gem_bn', 'study8_validation_winner': 'kd06_decay30',
    'manuscript_replay_restricted_kd': 'kd06_replay_mean_decay50',
    'source_archived_validation_lock_sha256': '73faaa4a136dccfb75c4b3f866a9728d717072ac63b5d147cfa97638faa76666'}
REFERENCE_TEST_B64 = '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'

if __name__ == "__main__":
    main()
