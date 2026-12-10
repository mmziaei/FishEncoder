#!/usr/bin/env python3
"""Linux process scheduler and measured concurrency tuner for the reviewer runner.
Place beside run_reviewer_three_seeds.py. No modification of the native trainer.
"""
from __future__ import annotations
import argparse, csv, gc, json, math, os, shutil, signal, statistics, subprocess, sys, tempfile, time, hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENC = 's8_mixstyle_gem_bn'
WORKLOADS = {'pst': 60, 'replay': 45, 'kd': 45, 'fresh': 45, 'joint': 45}
VARIANTS = {'replay': 'fresh_replay', 'kd': 'fresh_replay_distillation', 'fresh': 'fresh_only', 'joint': 'joint_all'}
THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def need(ok, msg):
    if not ok: raise RuntimeError(msg)


def writej(p, d):
    p = Path(p);
    p.parent.mkdir(parents=True, exist_ok=True);
    q = p.with_suffix(p.suffix + '.tmp');
    q.write_text(json.dumps(d, indent=2, allow_nan=False, default=str) + '\n');
    q.replace(p)


def readj(p): return json.loads(Path(p).read_text())


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def writecsv(p, rows):
    if not rows: return
    p = Path(p);
    p.parent.mkdir(parents=True, exist_ok=True);
    q = p.with_suffix(p.suffix + '.tmp')
    with q.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)));
        w.writeheader();
        w.writerows(rows)
    q.replace(p)


def ints(s):
    xs = sorted(set(int(x) for x in s.split(',')));
    need(xs and min(xs) >= 0, 'Invalid integer list');
    return xs


def cpu_budget():
    n = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    try:
        q, p = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if q != 'max': n = min(n, max(1, int(q) // int(p)))
    except (OSError, ValueError):
        pass
    return n


def mem_gib():
    vals = []
    try:
        vals.append(next(int(x.split()[1]) * 1024 for x in Path('/proc/meminfo').read_text().splitlines() if
                         x.startswith('MemAvailable:')))
    except (OSError, StopIteration):
        pass
    try:
        m = Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if m != 'max': vals.append(max(0, int(m) - int(Path('/sys/fs/cgroup/memory.current').read_text())))
    except (OSError, ValueError):
        pass
    return min(vals) / 1024 ** 3 if vals else None


def shm_gib(): return shutil.disk_usage('/dev/shm').free / 1024 ** 3 if Path('/dev/shm').is_dir() else None


def gpu(gpu_index):
    try:
        s = subprocess.check_output(
            ['nvidia-smi', '-i', str(gpu_index), '--query-gpu=memory.total,memory.used,utilization.gpu,power.draw',
             '--format=csv,noheader,nounits'], text=True, stderr=subprocess.DEVNULL, timeout=5).strip().splitlines()[0]
        a, b, c, d = [x.strip() for x in s.split(',')]
        return dict(gpu_total_mib=float(a), gpu_used_mib=float(b), gpu_util_percent=float(c),
                    gpu_power_w=float(d) if d.replace('.', '', 1).isdigit() else None)
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return {}


def cpu_snapshot():
    try:
        vals = list(map(int, Path('/proc/stat').read_text().splitlines()[0].split()[1:9]));
        return sum(vals), vals[3] + vals[4]
    except (OSError, ValueError, IndexError):
        return None


def telemetry(gpu_index, previous=None):
    cur = cpu_snapshot();
    c = None
    if cur and previous and cur[0] > previous[0]: c = 100 * (1 - (cur[1] - previous[1]) / (cur[0] - previous[0]))
    return dict(time=time.time(), host_cpu_percent=c, ram_available_gib=mem_gib(), shm_free_gib=shm_gib(),
                **gpu(gpu_index)), cur


def resource_ok(n, w, t, cache, eval_workers=0):
    # Allow headroom for main process, DataLoader workers, and native libraries.
    budget = cpu_budget();
    available = mem_gib();
    shm = shm_gib()
    return n * (w + 2 * eval_workers + t + 1) <= max(2, budget - 2) and (
                available is None or n * (cache + 3.0) + 5 <= available) and (
                shm is None or n * (w * 2 * 64 + eval_workers * 4 * 128) * 3 * 128 * 128 * 4 / 1024 ** 3 <= .65 * shm)


def child_env(threads):
    e = os.environ.copy();
    e.update({k: str(threads) for k in THREAD_ENV});
    e['MPLBACKEND'] = 'Agg';
    e['PYTHONUNBUFFERED'] = '1';
    return e


def set_threads(n):
    os.environ.update({k: str(n) for k in THREAD_ENV});
    os.environ['MPLBACKEND'] = 'Agg'
    import torch, cv2
    torch.set_num_threads(n);
    torch.set_num_interop_threads(1);
    cv2.setNumThreads(1)
    return torch


def stop_processes(procs):
    # Children own process groups including their PyTorch DataLoader workers.
    for p in procs:
        # Even an exited leader may leave DataLoader descendants in its group.
        try:
            os.killpg(p.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    end = time.monotonic() + 5
    for p in procs:
        try:
            p.wait(timeout=max(.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def launch(mode, spec, log):
    with Path(log).open('w') as f:
        return subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()), mode, json.dumps(spec)], cwd=ROOT,
                                env=child_env(spec['threads']), stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)


def runner_settings(R, spec):
    R.TRAIN_WORKERS = int(spec['workers']);
    R.EVAL_WORKERS = int(spec.get('eval_workers', 0));
    R.CACHE_EVAL_GIB = float(spec['cache_gib'])
    if spec.get('out'): R.OUT = Path(spec['out']).resolve()
    if spec.get('data_root'): R.DATA_ROOT = Path(spec['data_root']).expanduser().resolve()
    if spec.get('device'): R.DEVICE = spec['device']
    need(isinstance(R.PST_VARIANTS, tuple) and isinstance(R.CST_VARIANTS, tuple) and isinstance(R.CONTROLS, tuple),
         'Candidate lists must be tuples; for one PST variant use a trailing comma.')
    need(R.CACHE_EVAL_GIB == 0 or R.EVAL_WORKERS == 0, 'Eval cache requires EVAL_WORKERS=0')


def bench_child(spec):
    # Native imports happen only here so each trial starts with a clean process,
    # fresh DataLoader worker pools and fresh eval cache.
    import torch
    import cv2
    import run_reviewer_three_seeds as R
    torch.set_num_threads(spec['threads'])
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    R.TRAIN_WORKERS = spec['train_workers']
    R.EVAL_WORKERS = spec['eval_workers']
    R.CACHE_EVAL_GIB = spec['cache_gib']
    if spec['device'] is not None:
        R.DEVICE = spec['device']
    if spec['data_root'] is not None:
        R.DATA_ROOT = Path(spec['data_root']).expanduser().resolve()
    if not R.DATA_ROOT.is_dir() or not (R.DATA_ROOT / 'S03' / 'pool').is_dir():
        raise RuntimeError('DATA_ROOT is invalid; use --data-root or configure your runner')
    R.REF = R.readj(ROOT / 'reviewer_reference.json')
    R.ROLES, R.IDS = R.identities_from_ref()
    R.init_modules()
    if R.DEVICE_OBJ.type != 'cuda':
        raise RuntimeError('Benchmark requires CUDA')
    print('[BENCH CONFIG]', spec, flush=True)
    print('[BENCH FAST_S8]', R.FAST_S8, 'timing only; production audit still mandatory', flush=True)
    f, seed = spec['fold'], spec['seed']
    roles = R.ROLES[str(f)]
    train, val, test = (roles[k] for k in ('train', 'validation', 'test'))
    kind = spec['workload']
    records = []
    limit = spec['warmup'] + spec['measure']
    if spec['warmup'] < 4 or limit >= 30:
        raise RuntimeError('Require warmup >= 4 and total benchmark epochs < 30')

    class BenchmarkDone(Exception):
        pass

    with tempfile.TemporaryDirectory(prefix='fish_speed_', dir=spec['scratch']) as tmp:
        R.OUT = Path(tmp)
        # For KD timing, use an actual trusted PST checkpoint if supplied; otherwise
        # same architecture/pretrained weights suffice to time the teacher forward.
        teacher = None
        if kind == 'pst':
            cfg = R.pst_cfg(seed, ENC, 'S03', f)
            R.build_pst(ENC)
            api = R.PST
        else:
            v = VARIANTS[kind]
            cfg = R.cst_cfg(seed, v, ENC, f)
            R.build_cst(ENC)
            R.CST.REVIEWER_PLATEAU_EPOCHS = ()
            if kind == 'joint':
                R.CST.make_train_loader = R.joint_loader
            if kind == 'kd':
                if spec['teacher']:
                    teacher = Path(spec['teacher']).expanduser().resolve()
                    if not teacher.is_file():
                        raise FileNotFoundError(teacher)
                else:
                    teacher = Path(tmp) / 'timing_teacher.pt'
                    R.BASE.set_seed(seed + f)
                    m = R.architecture(ENC, len(train), cfg.emb_dim, True, 'CST', R.FAST_S8)
                    torch.save({'model': m.state_dict(),
                                'train_identity_to_label': {x: i for i, x in enumerate(sorted(train))}}, teacher)
                    del m
            api = R.BASE
        need(cfg.min_epochs > limit, 'Benchmark must stop before checkpoint selection')
        need(cfg.test_every == 0, 'No test queries during benchmarking')
        orig = api.append_csv
        last = time.perf_counter()

        def hook(path, row, fieldnames):
            nonlocal last
            if Path(path).name != 'training_history.csv':
                return orig(path, row, fieldnames)
            torch.cuda.synchronize(R.DEVICE_OBJ)
            now = time.perf_counter()
            n = int(row['epoch'])
            secs = float(row['epoch_time_sec'])
            full = now - last
            last = now
            loss = float(row['loss'])
            if not all(math.isfinite(x) for x in (secs, full, loss)):
                raise RuntimeError('Non-finite benchmark timing or loss')
            records.append(dict(epoch=n, train_seconds=secs, full_seconds=full,
                                images_per_sec=float(row['images_per_sec']),
                                peak_memory_mb=float(row['peak_memory_mb'])))
            print(f'[BENCH EPOCH] {n}/{limit} train={secs:.3f}s full={full:.3f}s', flush=True)
            if n == spec['warmup']:
                writej(spec['ready'], {'pid': os.getpid(), 'epoch': n})
                deadline = time.monotonic() + spec['timeout']
                while not Path(spec['go']).exists():
                    need(time.monotonic() < deadline, 'Warm-up barrier timeout')
                    time.sleep(.03)
                last = time.perf_counter()
            if n >= limit:
                raise BenchmarkDone()

        api.append_csv = hook
        try:
            if kind == 'pst':
                R.PST.train_one_fold(cfg, f, train, val, test, R.IDS, Path(tmp) / 'pst_timing', R.DEVICE_OBJ)
            else:
                # Last adaptation is representative of the largest replay/joint dataset.
                s = 'S06'
                replay = [x for previous in R.SESSIONS[:R.SESSIONS.index(s)]
                          for x in
                          R.CST.seed_replay_from_source(cfg, previous, train)] if cfg.replay_per_session else []
                R.CST.run_transition_fold(cfg, f, train, val, test, R.IDS,
                                          'S05', s, s, (), None, teacher, replay,
                                          Path(tmp) / 'cst_timing', R.DEVICE_OBJ)
        except BenchmarkDone:
            pass
        finally:
            api.append_csv = orig
        if len(records) != limit:
            raise RuntimeError(f'Incomplete trial: {len(records)} / {limit} epochs')
        measured = records[spec['warmup']:]
        result = dict(spec=spec, epochs=records,
                      median_train_seconds=statistics.median(x['train_seconds'] for x in measured),
                      median_full_seconds=statistics.median(x['full_seconds'] for x in measured),
                      median_images_per_sec=statistics.median(x['images_per_sec'] for x in measured),
                      max_gpu_memory_mb=max(x['peak_memory_mb'] for x in measured),
                      eval_cache_stats=R.CACHE_STATS)
        result['done_monotonic'] = time.monotonic()
        writej(Path(spec['result']), result)


def benchmark(args):
    import run_reviewer_three_seeds as R
    ns = ints(args.parallel);
    ws = ints(args.worker_grid);
    ts = ints(args.thread_grid)
    need(ns[0] >= 1 and ts[0] >= 1 and 1 in ns, 'Include one-job baseline and positive thread counts')
    need(args.warmup >= 4 and args.measure >= 2 and args.warmup + args.measure < 30,
         'Require warmup>=4, measure>=2, total<30')
    need(args.max_refine >= 0 and args.finalists >= 1 and args.timeout >= 1 and args.gpu_headroom_gib >= 0,
         'Invalid tuning settings')
    workloads = list(dict.fromkeys(args.workloads.split(',')));
    need('kd' in workloads and set(workloads) <= set(WORKLOADS), 'Include kd; valid workloads: ' + ','.join(WORKLOADS))
    out = Path(args.out).resolve() if args.out else ROOT / 'outputs' / (
                'parallel_benchmark_' + time.strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True, exist_ok=False);
    cache = float(args.cache_gib if args.cache_gib is not None else R.CACHE_EVAL_GIB)
    ew = int(args.eval_workers if args.eval_workers is not None else R.EVAL_WORKERS);
    need(cache >= 0 and ew >= 0 and (cache == 0 or ew == 0),
         'Invalid eval workers/cache; eval cache requires zero eval workers')
    baseline_w = int(args.workers if args.workers is not None else R.TRAIN_WORKERS);
    baseline = (1, baseline_w, ts[0])
    info = dict(cpu_budget=cpu_budget(), available_ram_gib=mem_gib(), shm_free_gib=shm_gib(), gpu=gpu(args.gpu_index),
                cache_gib=cache, eval_workers=ew, baseline=baseline,
                runner_sha256=sha(ROOT / 'run_reviewer_three_seeds.py'), workloads=workloads)
    writej(out / 'environment.json', info);
    print('[SYSTEM]', json.dumps(info, indent=2), flush=True)
    need(bool(info['gpu']), 'nvidia-smi unavailable or wrong --gpu-index')
    need(info['gpu']['gpu_used_mib'] < 2048, 'GPU already in use; stop other training/benchmarks first')
    trials = {};
    summaries = [];
    trialno = 0

    def trial(key, workload):
        nonlocal trialno
        pair = (key, workload)
        if pair in trials: return trials[pair]
        n, w, t = key
        if not resource_ok(n, w, t, cache, ew): print('[SKIP budget]', key, workload, flush=True);trials[
            pair] = None;return None
        trialno += 1;
        name = f'{trialno:03d}_{workload}_jobs{n}_workers{w}_threads{t}';
        folder = out / name;
        folder.mkdir();
        go = folder / 'go';
        procs = [];
        specs = [];
        samples = [];
        prev = None;
        started = time.monotonic();
        release = None;
        error = None;
        last_report = 0
        print(f'\n[TRIAL {trialno}] {workload}: {n} parallel | {w} train workers/job | {t} CPU threads/job', flush=True)
        try:
            for i in range(n):
                spec = dict(threads=t, train_workers=w, eval_workers=ew, cache_gib=cache, workload=workload,
                            warmup=args.warmup, measure=args.measure, scratch=str(folder),
                            result=str(folder / f'job{i + 1:02d}.json'),
                            ready=str(folder / f'job{i + 1:02d}.ready.json'), go=str(go), timeout=args.timeout,
                            teacher=None, data_root=args.data_root, device=args.device, fold=1 + i % 5,
                            seed=(42, 123, 2026)[(i // 5) % 3])
                specs.append(spec);
                procs.append(launch('_bench_child', spec, folder / f'job{i + 1:02d}.log'))
            while True:
                now = time.monotonic();
                need(now - started < args.timeout, 'Trial timeout')
                failed = [i + 1 for i, p in enumerate(procs) if p.poll() not in (None, 0)];
                need(not failed, 'Child failure: ' + str(failed))
                ready = sum(Path(s['ready']).exists() for s in specs);
                done = sum(Path(s['result']).exists() for s in specs)
                if ready == n and release is None: release = time.monotonic();go.touch();print(
                    '[MEASURE] all jobs warmed up; synchronized release', flush=True)
                sample, prev = telemetry(args.gpu_index, prev);
                sample.update(measuring=release is not None, ready=ready, done=done);
                samples.append(sample)
                if sample.get('ram_available_gib') is not None: need(sample['ram_available_gib'] >= 3,
                                                                     'RAM headroom below 3 GiB')
                if sample.get('shm_free_gib') is not None: need(sample['shm_free_gib'] >= .5,
                                                                'Shared memory headroom below 0.5 GiB')
                if now - last_report >= 5:
                    ramfree = sample.get('ram_available_gib');
                    ramtext = f'{ramfree:.1f} GiB' if ramfree is not None else 'n/a'
                    print(
                        f'  ready {ready}/{n} | done {done}/{n} | GPU {sample.get("gpu_util_percent", "?")}% | VRAM {sample.get("gpu_used_mib", 0) / 1024:.1f} GiB | RAM free {ramtext} | {now - started:.0f}s',
                        flush=True);
                    last_report = now
                if all(p.poll() is not None for p in procs): break
                time.sleep(.75)
            need(release is not None and all(Path(s['result']).exists() for s in specs), 'Missing benchmark results')
            results = [readj(s['result']) for s in specs];
            seconds = max(x['done_monotonic'] for x in results) - release;
            need(seconds > 0, 'Invalid group wall time')
            peak = max((s.get('gpu_used_mib', 0) for s in samples), default=0);
            total = info['gpu']['gpu_total_mib'];
            ram = min((s['ram_available_gib'] for s in samples if s['ram_available_gib'] is not None), default=999)
            need(any('gpu_used_mib' in s and s['measuring'] for s in samples),
                 'No GPU telemetry during measured epochs')
            safe = total - peak >= args.gpu_headroom_gib * 1024 and ram >= 5
            measured = [s for s in samples if s['measuring']];
            utils = [s['gpu_util_percent'] for s in measured if 'gpu_util_percent' in s];
            cpus = [s['host_cpu_percent'] for s in measured if s['host_cpu_percent'] is not None]
            row = dict(jobs=n, workers=w, cpu_threads=t, workload=workload, cache_gib=cache, eval_workers=ew,
                       seconds_per_job_epoch=seconds / (n * args.measure),
                       aggregate_epochs_per_second=n * args.measure / seconds, measurement_wall_seconds=seconds,
                       median_individual_epoch_seconds=statistics.median(x['median_full_seconds'] for x in results),
                       peak_gpu_used_gib=peak / 1024, min_ram_available_gib=ram,
                       mean_gpu_util_percent=statistics.mean(utils) if utils else None,
                       mean_host_cpu_percent=statistics.mean(cpus) if cpus else None, safe=safe, trial=name)
            summaries.append(row);
            writecsv(out / 'trial_results.csv', summaries);
            trials[pair] = row if safe else None;
            print('[RESULT]', json.dumps(row), flush=True);
            return trials[pair]
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            error = str(exc);
            trials[pair] = None;
            print('[FAILED]', error, 'logs:', folder, flush=True);
            return None
        finally:
            stop_processes(procs);
            writecsv(folder / 'telemetry.csv', samples);
            writej(folder / 'status.json', {'error': error, 'elapsed_seconds': time.monotonic() - started})

    # Tune the expensive KD workload first. Include existing single-job setup.
    trial(baseline, 'kd')
    for n in ns:
        possible = [w for w in ws if resource_ok(n, w, ts[0], cache, ew)]
        if possible: trial((n, min(possible, key=lambda x: abs(x - min(8, max(1, cpu_budget() // n - 3)))), ts[0]),
                           'kd')

    def ranked():
        return sorted((row for (key, k), row in trials.items() if k == 'kd' and row is not None),
                      key=lambda x: x['seconds_per_job_epoch'])

    need(ranked(), 'No successful KD benchmark; inspect logs')
    best_ns = list(dict.fromkeys(r['jobs'] for r in ranked()))[:2]
    # Bounded refinement: try nearby worker counts and thread budget on the top two concurrency levels.
    by_n = []
    for n in best_ns:
        refine = []
        b = next(r for r in ranked() if r['jobs'] == n);
        w0 = b['workers']
        eligible = [w for w in ws if resource_ok(n, w, ts[0], cache, ew)]
        for w in sorted(eligible, key=lambda w: abs(w - w0))[:4]:
            for t in ts:
                if ((n, w, t), 'kd') not in trials and resource_ok(n, w, t, cache, ew): refine.append((n, w, t))
        by_n.append(refine)
    refine = [group[i] for i in range(max(map(len, by_n), default=0)) for group in by_n if i < len(group)]
    for key in refine[:args.max_refine]: trial(key, 'kd')
    final = [];
    seen = set()
    for row in ranked():
        k = (row['jobs'], row['workers'], row['cpu_threads'])
        if k not in seen: final.append(k);seen.add(k)
        if len(final) >= args.finalists: break
    if baseline not in seen and trials.get((baseline, 'kd')): final.append(baseline)
    scores = []
    # Benchmark all requested workloads with each finalist. Weight by actual reduced-plan counts.
    for key in final:
        rows = [trial(key, k) for k in workloads]
        if any(x is None for x in rows): continue
        denom = sum(WORKLOADS[x['workload']] for x in rows);
        score = sum(WORKLOADS[x['workload']] * x['seconds_per_job_epoch'] for x in rows) / denom
        scores.append(dict(jobs=key[0], workers=key[1], cpu_threads=key[2], eval_workers=ew, cache_gib=cache,
                           weighted_seconds_per_job_epoch=score,
                           peak_gpu_used_gib=max(x['peak_gpu_used_gib'] for x in rows),
                           min_ram_available_gib=min(x['min_ram_available_gib'] for x in rows),
                           **{x['workload'] + '_seconds_per_job_epoch': x['seconds_per_job_epoch'] for x in rows}))
        writecsv(out / 'final_rankings.csv', sorted(scores, key=lambda x: x['weighted_seconds_per_job_epoch']))
    need(scores, 'No safe finalist passed all requested workloads; inspect logs')
    scores.sort(key=lambda x: x['weighted_seconds_per_job_epoch']);
    best = scores[0];
    base = next((r for r in scores if (r['jobs'], r['workers'], r['cpu_threads']) == baseline), None)
    if base: best['speedup_vs_single_baseline'] = base['weighted_seconds_per_job_epoch'] / best[
        'weighted_seconds_per_job_epoch']
    best.update(device=args.device or R.DEVICE, gpu_index=args.gpu_index, workloads=workloads,
                runner_sha256=info['runner_sha256'])
    writej(out / 'best_settings.json', best);
    print('\n[BEST MEASURED]', json.dumps(best, indent=2), flush=True);
    print('[RESULTS]', out, flush=True)
    print('Run: python -u parallel_reviewer.py train --settings ' + str(
        out / 'best_settings.json') + ' --out outputs/reviewer_three_seeds_parallel', flush=True)


def production_child(spec):
    set_threads(spec['threads'])
    import run_reviewer_three_seeds as R
    runner_settings(R, spec)
    need(sha(ROOT / 'run_reviewer_three_seeds.py') == spec['runner_sha256'], 'Runner changed after launch')
    R.DATA_ROOT = R.DATA_ROOT.resolve();
    R.OUT = R.OUT.resolve();
    R.REF = R.readj(ROOT / 'reviewer_reference.json');
    R.ROLES, R.IDS = R.identities_from_ref()
    R.init_modules();
    R.SEEDS = (spec['seed'],);
    R.FOLDS = (spec['fold'],)
    local = Path(spec['result']).parent
    original_j, original_c = R.writej, R.writec

    # Native training outputs are already unique per seed / variant / session / fold.
    # Redirect the only two shared report paths so subprocesses cannot race.
    def safe_j(path, obj):
        if Path(path) == R.OUT / 'eval_cache_stats.json': path = local / 'eval_cache_stats.json'
        return original_j(path, obj)

    def safe_c(path, rows):
        if Path(
            path) == R.OUT / 'reports' / 'pst_to_cst_teacher_compatibility.csv': path = local / 'teacher_compatibility.csv'
        return original_c(path, rows)

    R.writej, R.writec = safe_j, safe_c
    if spec['kind'] == 'PST':
        R.PST_VARIANTS = (spec['variant'],)
        rows = R.train_pst()
    else:
        R.ALL_CST = (spec['variant'],)
        if spec['seed'] != spec['first_seed']: R.PLATEAU_EPOCHS = ()
        rows = R.train_cst(spec['pst_selection'])
    writej(spec['result'],
           dict(kind=spec['kind'], seed=spec['seed'], fold=spec['fold'], variant=spec['variant'], rows=rows))


def job_specs(R, kind, ps=None):
    variants = R.PST_VARIANTS if kind == 'PST' else R.ALL_CST
    # Independent chains. CST transitions within a chain remain sequential.
    for seed in R.SEEDS:
        for fold in R.FOLDS:
            for variant in variants:
                sessions = R.SESSIONS[:4] if kind == 'PST' else R.SESSIONS[1:4]
                folders = [str((R.pst_dir if kind == 'PST' else R.cst_dir)(seed, variant, s, fold)) for s in sessions]
                yield dict(kind=kind, seed=seed, fold=fold, variant=variant, pst_selection=ps, first_seed=R.SEEDS[0],
                           sessions=list(sessions), folders=folders)


def complete_folder(folder):
    p = Path(folder);
    return (p / 'reviewer_complete.json').is_file() and (p / 'reviewer_temporal' / 'complete.json').is_file()


def last_epoch(folder):
    p = Path(folder) / 'training_history.csv'
    try:
        with p.open(newline='') as f:
            reader = csv.DictReader(f);
            last = None
            for row in reader: last = row
        if last and last.get('epoch'):
            result = dict(epoch=int(last['epoch']), map5_percent=100 * float(last['val_image_mapr']),
                          training_epoch_seconds=float(last['epoch_time_sec']),
                          epochs_without_improvement=int(last.get('epochs_without_improvement') or 0))
            if all(math.isfinite(x) for x in result.values()): return result
    except (OSError, ValueError, KeyError, csv.Error):
        pass
    return {}


def job_state(s):
    done = sum(complete_folder(f) for f in s['folders']);
    state = dict(seed=s['seed'], fold=s['fold'], variant=s['variant'], completed=done, total=len(s['folders']))
    for session, folder in zip(s['sessions'], s['folders']):
        if complete_folder(folder): continue
        p = Path(folder);
        state.update(session=session,
                     status='temporal validation' if (p / 'reviewer_complete.json').is_file() else 'training / startup',
                     **last_epoch(folder));
        break
    return state


def bar(done, total, width=24):
    n = round(width * done / max(total, 1));
    return '[' + '#' * n + '-' * (width - n) + ']'


def run_phase(R, kind, spec, ps=None):
    tasks = list(job_specs(R, kind, ps));
    pending = list(tasks);
    active = [];
    rows = [];
    teachers = [];
    completed_groups = 0
    total = len(tasks) * len(tasks[0]['folders']) if tasks else 0
    other_kind = 'CST' if kind == 'PST' else 'PST';
    other = list(job_specs(R, other_kind, ps if kind == 'PST' else None))
    all_folders = [f for t in tasks + other for f in t['folders']];
    overall_total = len(all_folders)
    initial = sum(complete_folder(f) for t in tasks for f in t['folders']);
    started = time.monotonic();
    last_print = 0;
    prev = None
    logroot = R.OUT / 'parallel_logs' / kind / time.strftime('%Y%m%d_%H%M%S');
    logroot.mkdir(parents=True, exist_ok=False)
    # Avoid retaining unused allocations from preflight in the parent process.
    gc.collect()
    if R.DEVICE_OBJ.type == 'cuda': R.TORCH.cuda.empty_cache()
    print(
        f'\n[PHASE {kind}] {len(tasks)} independent groups, {total} training+validation jobs; {initial} already present; parallel={spec["jobs"]}',
        flush=True)
    try:
        while pending or active:
            while pending and len(active) < spec['jobs']:
                job = pending.pop(0);
                tag = f'seed{job["seed"]}_fold{job["fold"]:02d}_{job["variant"]}';
                folder = logroot / tag;
                folder.mkdir();
                payload = {**spec, **job, 'result': str(folder / 'result.json')}
                proc = launch('_production_child', payload, folder / 'train.log');
                active.append((proc, payload, folder));
                print(f'[START {kind}] {tag} pid={proc.pid} | {len(pending)} groups queued', flush=True)
            for proc, payload, folder in active[:]:
                code = proc.poll()
                if code is None: continue
                need(code == 0 and Path(payload['result']).is_file(), f'Job failed (exit={code}): {folder}/train.log')
                result = readj(payload['result']);
                need(all(result[k] == payload[k] for k in ('kind', 'seed', 'fold', 'variant')), 'Result job mismatch')
                need(all(complete_folder(f) for f in payload['folders']), 'Native completion markers missing')
                rows.extend(result['rows']);
                completed_groups += 1;
                active.remove((proc, payload, folder))
                cp = folder / 'teacher_compatibility.csv'
                if cp.is_file(): teachers.extend(R.readc(cp))
                print(f'[FINISHED {kind}] seed={payload["seed"]} fold={payload["fold"]} {payload["variant"]}',
                      flush=True)
            now = time.monotonic()
            if now - last_print >= spec['progress_interval'] or not (pending or active):
                done = sum(complete_folder(f) for t in tasks for f in t['folders']);
                overall = sum(complete_folder(f) for f in all_folders);
                elapsed = now - started;
                new = max(0, done - initial)
                eta = elapsed * (total - done) / new if new > 0 else None
                states = [job_state(p) for _, p, _ in active];
                sample, prev = telemetry(spec['gpu_index'], prev)
                # No estimate until at least one complete training+validation job.
                e = f'{eta / 60:.1f} min' if eta is not None else 'collecting timing'
                gu = sample.get('gpu_util_percent');
                gm = sample.get('gpu_used_mib');
                gt = sample.get('gpu_total_mib');
                ram = sample.get('ram_available_gib');
                cu = sample.get('host_cpu_percent')
                g = f'GPU {gu:.0f}% | VRAM {gm / 1024:.1f}/{gt / 1024:.0f} GiB' if gu is not None and gm is not None and gt else 'GPU n/a'
                r = f' | RAM available {ram:.1f} GiB' if ram is not None else '';
                c = f' | host CPU {cu:.0f}%' if cu is not None else ''
                print(
                    f'\n[PROGRESS] ALL {bar(overall, overall_total)} {overall}/{overall_total} ({100 * overall / max(1, overall_total):.1f}%) | {kind} {done}/{total} | active {len(active)} | queued groups {len(pending)} | phase ETA {e}\n  {g}{c}{r}',
                    flush=True)
                for state in states:
                    epoch = f'epoch {state["epoch"]:03d} | val mAP@5 {state["map5_percent"]:.2f}% | train {state["training_epoch_seconds"]:.2f}s/epoch' if 'epoch' in state else 'initializing'
                    print(
                        f'  seed {state["seed"]} | fold {state["fold"]} | {state["variant"]} | {state.get("session", "done")} | {state.get("status", "done")} | {epoch}',
                        flush=True)
                writej(R.OUT / 'parallel_progress.json',
                       dict(phase=kind, overall_completed=overall, overall_total=overall_total, phase_completed=done,
                            phase_total=total, active=states, queued_groups=len(pending), elapsed_seconds=elapsed,
                            estimated_phase_remaining_seconds=eta, telemetry=sample, log_directory=str(logroot)));
                last_print = now
            if active: time.sleep(1)
        need(completed_groups == len(tasks), 'Scheduler missing groups')
        if kind == 'CST':
            # The native compatibility check ran once per variant group. Keep all
            # copies for audit, and the worst observed difference per seed/fold.
            checks = {}
            for r in teachers:
                k = (int(r['seed']), int(r['fold']), r['encoder']);
                v = float(r['max_abs'])
                checks[k] = max(v, checks.get(k, 0.0))
            need(len(checks) == len(R.SEEDS) * len(R.FOLDS), 'Missing teacher compatibility checks')
            R.writec(R.OUT / 'reports' / 'pst_to_cst_teacher_compatibility.csv',
                     [dict(seed=s, fold=f, encoder=e, max_abs=v) for (s, f, e), v in sorted(checks.items())])
        return rows
    finally:
        stop_processes([p for p, _, _ in active])


def production(args):
    import run_reviewer_three_seeds as R
    settings = readj(args.settings) if args.settings else {}

    def pick(name, default):
        val = getattr(args, name, None);
        return val if val is not None else settings.get(name, default)

    spec = dict(jobs=int(pick('jobs', 2)), workers=int(pick('workers', R.TRAIN_WORKERS)),
                threads=int(args.threads if args.threads is not None else settings.get('cpu_threads', 1)),
                eval_workers=int(pick('eval_workers', R.EVAL_WORKERS)),
                cache_gib=float(pick('cache_gib', R.CACHE_EVAL_GIB)),
                gpu_index=int(args.gpu_index if args.gpu_index is not None else settings.get('gpu_index', 0)),
                device=args.device or settings.get('device', R.DEVICE),
                data_root=str(Path(args.data_root).expanduser().resolve()) if args.data_root else str(
                    R.DATA_ROOT.resolve()),
                out=str(Path(args.out).expanduser().resolve()) if args.out else str(R.OUT.resolve()),
                progress_interval=args.progress_interval, runner_sha256=sha(ROOT / 'run_reviewer_three_seeds.py'))
    need(spec['jobs'] >= 1 and spec['workers'] >= 0 and spec['threads'] >= 1 and spec['eval_workers'] >= 0 and spec[
        'cache_gib'] >= 0 and spec['progress_interval'] >= 1, 'Invalid execution settings')
    if settings.get('runner_sha256'): need(settings['runner_sha256'] == spec['runner_sha256'],
                                           'Benchmark was made with a different runner file')
    runner_settings(R, spec);
    R.MODE = {'train': 'train_validate', 'test': 'test', 'audit': 'audit', 'plan': 'plan'}[args.command]
    if args.command == 'plan': R.main();print('[PARALLEL SETTINGS]', json.dumps(spec, indent=2));return
    need(resource_ok(spec['jobs'], spec['workers'], spec['threads'], spec['cache_gib'], spec['eval_workers']),
         'CPU/RAM/shared-memory budget exceeded; lower jobs or workers per job')
    import fcntl
    R.OUT.mkdir(parents=True, exist_ok=True)
    with (R.OUT / 'parallel_launcher.lock').open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another parallel launcher owns this output directory')
        # Separate execution manifest supplements the native experimental design.
        # Require fresh OUT when converting an old serial run, so stochastic
        # DataLoader or CPU-thread settings are not silently mixed.
        meta = R.OUT / 'parallel_execution.json';
        design = {k: v for k, v in spec.items() if k != 'progress_interval'};
        design['launcher_sha256'] = sha(__file__)
        if meta.exists():
            need(readj(meta) == design, 'Parallel settings or source changed; restore settings or use a new --out')
        else:
            need(not (R.OUT / 'experiment_design.json').exists(),
                 'Existing serial experiment: use a fresh --out; do not mix worker/thread settings')
            writej(meta, design)
        print('[PARALLEL SETTINGS]', json.dumps(spec, indent=2), flush=True)
        set_threads(spec['threads'])
        # Parent alone performs preflight, selection, reports, and locked final
        # test. Child processes reuse the original trainers, not threads.
        R.train_pst = lambda: run_phase(R, 'PST', spec)
        R.train_cst = lambda ps: run_phase(R, 'CST', spec, ps)
        R.main()
        if args.command == 'train':
            p = R.OUT / 'parallel_progress.json';
            final = readj(p) if p.is_file() else {}
            final.update(status='VALIDATION_COMPLETE', outer_test_queries_evaluated=False,
                         overall_completed=len(list(R.OUT.glob('seed_*/**/reviewer_complete.json'))),
                         selection_lock=str(R.OUT / 'selection_lock.json'));
            writej(p, final)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ('_bench_child', '_production_child'):
        fn = bench_child if sys.argv[1] == '_bench_child' else production_child
        fn(json.loads(sys.argv[2]));
        return
    parser = argparse.ArgumentParser(description=__doc__);
    subs = parser.add_subparsers(dest='command', required=True)
    b = subs.add_parser('benchmark', help='Measure and tune concurrent native training jobs')
    b.add_argument('--parallel', default='1,2,3,4,6,8,12');
    b.add_argument('--worker-grid', default='2,4,8,12,16,24,32');
    b.add_argument('--thread-grid', default='1,2');
    b.add_argument('--workers', type=int, help='Single-job baseline workers (default runner setting)');
    b.add_argument('--eval-workers', type=int);
    b.add_argument('--cache-gib', type=float);
    b.add_argument('--workloads', default='pst,replay,kd,fresh,joint');
    b.add_argument('--warmup', type=int, default=4);
    b.add_argument('--measure', type=int, default=5);
    b.add_argument('--max-refine', type=int, default=8);
    b.add_argument('--finalists', type=int, default=3);
    b.add_argument('--timeout', type=int, default=900);
    b.add_argument('--gpu-headroom-gib', type=float, default=4);
    b.add_argument('--gpu-index', type=int, default=0);
    b.add_argument('--device');
    b.add_argument('--data-root');
    b.add_argument('--out')
    for mode in ('plan', 'audit', 'train', 'test'):
        p = subs.add_parser(mode, help=f'{mode} using existing runner and separate worker processes');
        p.add_argument('--settings', help='best_settings.json from benchmark');
        p.add_argument('--jobs', type=int);
        p.add_argument('--workers', type=int);
        p.add_argument('--threads', type=int);
        p.add_argument('--eval-workers', type=int);
        p.add_argument('--cache-gib', type=float);
        p.add_argument('--gpu-index', type=int);
        p.add_argument('--device');
        p.add_argument('--data-root');
        p.add_argument('--out');
        p.add_argument('--progress-interval', type=float, default=15)
    args = parser.parse_args();
    need(sys.platform.startswith('linux'), 'This scheduler is intended for Linux')
    need((ROOT / 'run_reviewer_three_seeds.py').is_file(), 'Place this file beside run_reviewer_three_seeds.py')

    def interrupted(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, interrupted)
    if args.command == 'benchmark':
        benchmark(args)
    else:
        production(args)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\n[STOPPED] Active child process groups terminated. Completed checkpoints remain available for resume.',
              file=sys.stderr);sys.exit(130)
