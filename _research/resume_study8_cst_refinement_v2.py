#!/usr/bin/env python3
"""Resume the existing Study 8 with a guarded, artifact-based scheduler.

Put this ADDITIONAL file beside the UNCHANGED run_study8_cst_refinement.py.
Run with the same CUDA Python environment. The default PyCharm action audits
the existing run and resumes it. `inspect` performs the artifact audit only.

This version adds a fresh-process environment check, isolated failures, one bounded import retry,
resource-checked independent scheduler concurrency and longest-remaining-chain-first ordering.
It changes scheduling, progress accounting and recovery diagnostics only.
Workers still execute the original Study 8 file, with its real code hash,
frozen settings, losses, teacher chain and original stage-resume behavior.
Completed stages are verified and reused. An interrupted stage is retained
by the original trainer and restarted from epoch 1, not its last epoch.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

# ======================= PYCHARM SETTINGS =======================
MODE = "train_validate"  # "inspect" checks files without starting training.
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = None  # None = PROJECT_ROOT / outputs/study8_cst_refinement_v1
MIN_EXPECTED_COMPLETED_STAGES = 116  # Last trustworthy count in the supplied log.
# ===============================================================

RECOVERY_VERSION = "2.0.0-isolated-worker-recovery"
PARALLEL_CHAINS = 6  # Actual scheduler slots only; the frozen design jobs value is unchanged.
MAX_PARALLEL_CHAINS = 8
PHASE = "train_validate"
REQUIRED_STAGE_FILES = (
    "best_checkpoint.pt", "run_spec.json", "training_summary.json",
    "training_history.csv", "replay_memory.json",
    "validation/native/complete.json", "validation/native/raw.csv",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(data)
    return result.hexdigest()


def fingerprint(path):
    value = Path(path).stat()
    return (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def save_json(path, value):
    """For already-authorized diagnostic locations; do not use after guard failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


class OutputGuard:
    """Fail if the real output root or any watched immutable artifact changes."""

    def __init__(self, out):
        self.out = Path(out).absolute()
        require(self.out.is_dir(), f"Existing output directory is missing: {self.out}")
        root_stat = self.out.stat()
        self.root_identity = (root_stat.st_dev, root_stat.st_ino)
        self.watched = {}
        self.watch(self.out / "experiment_design.json")

    def watch(self, path):
        path = Path(path).absolute()
        require(path.is_file(), f"Required artifact is missing: {path}")
        observed = fingerprint(path)
        if path in self.watched:
            require(self.watched[path] == observed, f"Previously verified artifact changed: {path}")
        else:
            self.watched[path] = observed

    def check(self):
        try:
            current = self.out.stat()
        except OSError as exc:
            raise RuntimeError(f"Output directory became unavailable; refusing to recreate it: {self.out}") from exc
        require((current.st_dev, current.st_ino) == self.root_identity,
                f"Output directory was replaced/remounted; refusing to continue: {self.out}")
        for path, expected in self.watched.items():
            try:
                current = fingerprint(path)
            except OSError as exc:
                raise RuntimeError(f"Verified artifact became unavailable; stopping recovery: {path}") from exc
            require(current == expected, f"Verified artifact changed during recovery: {path}")


def safe_open_log(path, guard, on_repair=None):
    """Recreate an ancillary log parent only while the original experiment survives."""
    path = Path(path)
    for attempt in range(2):
        guard.check()
        absent = not path.parent.is_dir()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if absent and on_repair is not None:
                on_repair(f"Created missing worker-log directory: {path.parent}")
            # Exclusive create also avoids accidentally overwriting an earlier job log.
            return path.open("x", encoding="utf-8")
        except FileNotFoundError:
            if attempt:
                raise
    raise AssertionError("Unreachable")


def active_workers(out, runner):
    """Linux read-only process check, restricted to this runner and output tree."""
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    matches = []
    spec_root = Path(out).resolve() / "worker_specs"
    for folder in proc.iterdir():
        if not folder.name.isdigit() or int(folder.name) == os.getpid():
            continue
        try:
            parts = (folder / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if "_worker" not in parts or "--spec" not in parts:
                continue
            if not any(Path(part).name == Path(runner).name for part in parts if part):
                continue
            spec = Path(parts[parts.index("--spec") + 1]).resolve()
            if spec_root in spec.parents:
                matches.append(dict(pid=int(folder.name), spec=str(spec)))
        except (OSError, ValueError, IndexError):
            continue
    return sorted(matches, key=lambda item: item["pid"])


class ArtifactInventory:
    """Count verified canonical stages, independently of ephemeral progress JSON."""

    def __init__(self, S, B, settings, design, guard):
        self.S, self.B, self.settings, self.design, self.guard = S, B, settings, design, guard
        self.specs = B.job_specs(settings, PHASE)
        self.verified = {}
        self.rows = []
        self.issues = []

    def _verify_one(self, spec, stage, teacher_hash):
        S, B, settings = self.S, self.B, self.settings
        job = spec["payload"]
        folder = B.stage_dir(settings, job["seed"], job["fold"], job["variant"], stage)
        marker_path = folder / "stage_complete.json"
        before = fingerprint(marker_path)
        marker = B.verify_stage(folder)  # Original checker hashes every listed artifact.
        require(fingerprint(marker_path) == before, f"Stage marker changed while it was read: {marker_path}")
        require("shared_from" not in marker, "Study 8 does not contain shared-stage aliases")
        key = marker["key"]
        expected = dict(design_hash=settings["design_hash"], variant=job["variant"],
                        seed=job["seed"], fold=job["fold"], stage=stage,
                        teacher_sha256=teacher_hash)
        require(teacher_hash is not None and all(key.get(k) == v for k, v in expected.items()),
                f"Stage identity/design/rolling-teacher mismatch: {folder}")
        require(all(name in marker["files"] for name in REQUIRED_STAGE_FILES),
                f"Completion marker does not list essential stage artifacts: {folder}")
        run_spec = read_json(folder / "run_spec.json")
        require(run_spec["key"] == key and S.obj_hash(run_spec["config"]) == key["config_hash"],
                f"Run specification and stage key disagree: {folder}")
        require(run_spec["study"] == B.candidate_for(job["variant"]), f"Candidate definition changed: {folder}")
        evaluation = read_json(folder / "validation/native/complete.json")
        require(evaluation["key"]["phase"] == "validation"
                and evaluation["key"]["design_hash"] == settings["design_hash"]
                and evaluation["key"]["checkpoint_sha256"] == marker["files"]["best_checkpoint.pt"],
                f"Validation/checkpoint provenance mismatch: {folder}")
        require(evaluation["files"]["raw.csv"] == marker["files"]["validation/native/raw.csv"],
                f"Validation row fingerprints disagree: {folder}")
        self.guard.watch(marker_path)
        for relative in marker["files"]:
            require(not Path(relative).is_absolute() and ".." not in Path(relative).parts,
                    f"Invalid artifact path in completion marker: {marker_path}")
            self.guard.watch(folder / relative)
        return marker

    def refresh(self, *, collect_errors=False, verbose=False):
        self.guard.check()
        rows, issues = [], []
        for number, spec in enumerate(self.specs, 1):
            job = spec["payload"]
            teacher_hash = self.design["teachers"][f"{job['seed']}/{job['fold']}"]["sha256"]
            for stage in self.S.STAGES:
                token = (spec["job_id"], stage)
                folder = self.B.stage_dir(self.settings, job["seed"], job["fold"], job["variant"], stage)
                marker_path = folder / "stage_complete.json"
                row = dict(job_id=spec["job_id"], stage=stage, path=str(folder))
                if marker_path.is_file():
                    try:
                        if token not in self.verified:
                            self.verified[token] = self._verify_one(spec, stage, teacher_hash)
                        marker = self.verified[token]
                        teacher_hash = marker["files"]["best_checkpoint.pt"]
                        row["status"] = "VERIFIED_COMPLETE"
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                        if not collect_errors:
                            raise
                        row.update(status="INVALID_COMPLETE", error=str(exc))
                        issues.append(dict(path=str(folder), error=str(exc)))
                        teacher_hash = None
                else:
                    require(token not in self.verified, f"Previously verified stage disappeared: {folder}")
                    row["status"] = "INCOMPLETE" if folder.exists() else "NOT_STARTED"
                    teacher_hash = None
                rows.append(row)
            if verbose:
                print(f"[CHECK {number:02d}/{len(self.specs)}] {spec['job_id']} | "
                      f"verified stages {self.count}/{len(self.specs) * len(self.S.STAGES)}", flush=True)
        self.rows, self.issues = rows, issues
        self.guard.check()
        return self.summary()

    @property
    def count(self):
        return len(self.verified)

    def chain_count(self, spec):
        return sum((spec["job_id"], stage) in self.verified for stage in self.S.STAGES)

    def summary(self):
        total = len(self.specs) * len(self.S.STAGES)
        return dict(verified_stages=self.count, total_stages=total,
                    complete_chains=sum(self.chain_count(s) == len(self.S.STAGES) for s in self.specs),
                    total_chains=len(self.specs), remaining_stages=total - self.count,
                    incomplete_stages=sum(r["status"] == "INCOMPLETE" for r in self.rows),
                    not_started_stages=sum(r["status"] == "NOT_STARTED" for r in self.rows),
                    issues=self.issues, stages=self.rows)

    def verify_native_keys(self, R):
        """Use the unchanged engine's actual config/replay/teacher checks before reuse."""
        B, settings = self.B, self.settings
        for spec in self.specs:
            job = spec["payload"]
            candidate = B.candidate_for(job["variant"])
            cfg = B.make_config(R, settings, candidate, job["seed"], job["fold"])
            last = B.teacher_path(settings, job["seed"], job["fold"])
            for stage in self.S.STAGES:
                token = (spec["job_id"], stage)
                if token not in self.verified:
                    break
                replay = B.replay_for_stage(R, cfg, stage, R.ROLES[str(job["fold"])]["train"])
                key = B.stage_key(settings, candidate, job["seed"], job["fold"], stage,
                                  cfg, last, B.replay_fingerprint(R, replay))
                require(self.verified[token]["key"] == key,
                        f"Native resume configuration/teacher/replay key differs: {spec['job_id']}/{stage}")
                last = B.checkpoint_path(settings, job["seed"], job["fold"], job["variant"], stage)
        self.guard.check()


class StatusMonitor:
    def __init__(self, notify=print):
        self.cached, self.missing, self.notify = {}, set(), notify

    def read(self, spec, verified_count):
        job_id = spec["job_id"]
        try:
            value = read_json(spec["status_path"])
            require(isinstance(value, dict) and value.get("job_id") == job_id,
                    "Invalid worker status identity")
            self.cached[job_id] = value
            self.missing.discard(job_id)
            available = True
        except (OSError, ValueError, TypeError, RuntimeError):
            available = False
            value = dict(self.cached.get(job_id, dict(status="STARTING")))
            if job_id not in self.missing:
                self.notify(f"[STATUS UNAVAILABLE] {job_id}; completion still comes from verified stage artifacts.")
                self.missing.add(job_id)
        return dict(value, completed_stages=verified_count, total_stages=3,
                    status_file_available=available)


def guarded_write(path, value, guard):
    guard.check()
    save_json(path, value)


def worker_environment(settings):
    env = os.environ.copy()
    env.update({k: str(settings["threads"]) for k in
                ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS")})
    env.update(PYTHONUNBUFFERED="1", PYTHONHASHSEED="0", MPLBACKEND="Agg")
    if settings.get("pretrained_offline_workers", False):
        env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    return env


# Fresh interpreter, same import order and search paths as the native init_runtime.
PROBE_CODE = r"""
import json, sys, os
from pathlib import Path
root = Path(sys.argv[1])
for p in (root, root / 'src'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import torch
import cv2
import numpy as np
import torchvision, timm, PIL
expected = json.loads(sys.argv[2])
versions = dict(torch=torch.__version__, opencv=cv2.__version__, numpy=np.__version__,
                torchvision=torchvision.__version__, timm=timm.__version__, pillow=PIL.__version__)
print(json.dumps(dict(versions=versions, python=sys.executable, numpy_path=np.__file__,
                      torch_path=torch.__file__, cv2_path=cv2.__file__), default=str), flush=True)
if versions != expected:
    raise RuntimeError(f'Environment version mismatch: current={versions}; expected={expected}')
a = np.zeros((8, 8, 3), dtype=np.uint8)
assert torch.from_numpy(a).numpy().shape == a.shape
assert cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).shape == (8, 8)
assert torch.cuda.is_available(), 'CUDA unavailable'
assert torch.cuda.get_device_name(torch.device(sys.argv[3])) == sys.argv[4], 'GPU type changed'
print('IMPORT_AND_INTEROP_PASS', flush=True)
"""


def probe_environment(settings, design, timeout=120):
    try:
        completed = subprocess.run([sys.executable, '-u', '-c', PROBE_CODE, settings['root'],
                                    json.dumps(design['versions']), settings['device'], design['device_name']],
                                   cwd=settings['root'], env=worker_environment(settings),
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                   timeout=timeout, errors='replace')
        return completed.returncode == 0 and 'IMPORT_AND_INTEROP_PASS' in completed.stdout, completed.stdout
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, str(exc)


def choose_slots(B, settings, requested, pending_count, design):
    if pending_count == 0:
        return 1, []
    reasons = []
    for slots in range(min(requested, pending_count), 0, -1):
        try:
            # Resource estimate only: do not mutate settings or worker payloads.
            B.validate_parallel_resources(dict(settings, jobs=slots))
            tel = B._sp_telemetry(settings)
            total, used = tel.get('gpu_total_mib'), tel.get('gpu_used_mib')
            if total is not None and used is not None:
                # Conservative allowance; not a measured per-job peak or guarantee.
                require(total - used >= slots * 5 * 1024 + 4 * 1024,
                        'Insufficient GPU headroom for 5 GiB per slot plus 4 GiB reserve')
            return slots, reasons
        except RuntimeError as exc:
            reasons.append(f'{slots} slots: {exc}')
    raise RuntimeError('No safe scheduler concurrency: ' + '; '.join(reasons))


def import_failure(logfile):
    try:
        tail = Path(logfile).read_text(encoding='utf-8', errors='replace')[-32000:]
    except OSError:
        return False
    return any(s in tail for s in ('numpy._core.multiarray failed to import',
                                   'numpy._globals', 'cannot load module more than once per process',
                                   'Failed to initialize NumPy'))


def run_recovery_scheduler(S, B, specs, settings, phase, inventory, guard, R, session):
    require(phase == PHASE, "The recovery launcher permits validation training only")
    require(S.obj_hash({k: v for k, v in settings.items() if k != "design_hash"}) ==
            S.obj_hash({k: v for k, v in inventory.settings.items() if k != "design_hash"}),
            "Recovery and original launcher settings differ")
    specs = [dict(s) for s in specs]
    require(specs == inventory.specs, "Original scheduler job definitions changed")
    require(len({s["job_id"] for s in specs}) == len(specs), "Duplicate job IDs")
    inventory.B = B
    inventory.refresh()
    inventory.verify_native_keys(R)
    jobs = int(settings["jobs"])
    interval = float(settings.get("progress_interval", 15))
    require(jobs >= 1 and math.isfinite(interval) and interval >= 1, "Invalid scheduler settings")
    out, run_stamp = Path(settings["out"]), session["stamp"]
    logroot = out / "worker_logs" / phase / (run_stamp + "_recovery")
    specroot = out / "worker_specs" / phase / (run_stamp + "_recovery")
    env = worker_environment(settings)
    script = str(Path(S.__file__).resolve())
    results, pending, active = {}, [], []
    for index, spec in enumerate(specs):
        if inventory.chain_count(spec) == len(S.STAGES):
            results[spec["job_id"]] = dict(job_id=spec["job_id"], phase=phase, status="COMPLETE",
                                           completed_stages=3, unique_new_stages=3,
                                           recovery_origin="original artifacts and native stage keys verified")
            print(f"[RESUME VERIFIED CHAIN] {spec['job_id']} | no training", flush=True)
        else:
            pending.append((index, spec))
    baseline = inventory.count
    # Longest remaining chains first, then original job index. This reduces tail idle time.
    pending.sort(key=lambda item: (inventory.chain_count(item[1]), item[0]))
    jobs, reductions = choose_slots(B, settings, int(session['requested_parallel_chains']), len(pending),
                                    inventory.design)
    for reason in reductions:
        print('[RESOURCE LIMIT] ' + reason, flush=True)
    if pending:
        required = (len(specs) * len(S.STAGES) - baseline + 3 * jobs) * max(
            t['bytes'] for t in inventory.design['teachers'].values()) + 2 * 1024 ** 3
        require(shutil.disk_usage(out).free >= required,
                f'Not enough free disk for remaining work and retained partial stages: {required / 1024 ** 3:.1f} GiB estimated')
    print(f"[SCHEDULER] actual slots={jobs}; frozen design jobs={settings['jobs']}", flush=True)
    failed = {}
    attempts = {}
    launches_blocked = False
    session['actual_parallel_chains'] = jobs
    print(f"[RESUME] {baseline}/{len(specs) * 3} stages verified; "
          f"{len(specs) * 3 - baseline} stages remain; concurrency {jobs}.", flush=True)
    print("[RESUME] Unfinished stages restart at epoch 1; their previous folders are retained.", flush=True)
    session.update(initial_verified_stages=baseline, reused_complete_chains=len(results),
                   queued_chains=len(pending), log_directory=str(logroot), status="RUNNING")
    session_path = out / "recovery" / run_stamp / "recovery_session.json"
    guarded_write(session_path, session, guard)
    monitor = StatusMonitor(lambda message: print(message, flush=True))
    started, last_print = time.monotonic(), 0.0
    old_term = None

    def terminate(signum, frame):
        raise KeyboardInterrupt("Termination requested; stopping only this launcher's worker groups")

    try:
        old_term = signal.signal(signal.SIGTERM, terminate)
    except ValueError:
        pass
    try:
        while pending or active:
            while pending and len(active) < jobs and not launches_blocked:
                guard.check()
                eligible = next((i for i, (_, s) in enumerate(pending)
                                 if all(Path(p).is_file() for p in s.get("ready_paths", []))), None)
                if eligible is None:
                    break
                index, spec = pending.pop(eligible)
                payload = dict(spec, phase=phase, settings=dict(settings))
                attempt = attempts.get(spec['job_id'], 0) + 1
                attempts[spec['job_id']] = attempt
                suffix = '' if attempt == 1 else f'_retry{attempt - 1}'
                specfile = specroot / f"job_{index:04d}{suffix}.json"
                logfile = logroot / f"job_{index:04d}{suffix}.log"
                guarded_write(specfile, payload, guard)
                guarded_write(spec["status_path"],
                              dict(job_id=spec["job_id"], phase=phase, status="STARTING",
                                   completed_stages=inventory.chain_count(spec), total_stages=3,
                                   recovery_version=RECOVERY_VERSION), guard)
                flags = dict(start_new_session=True) if os.name != "nt" else dict(
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                with safe_open_log(logfile, guard, lambda msg: print(f"[LOG DIRECTORY] {msg}", flush=True)) as stream:
                    process = subprocess.Popen([sys.executable, "-u", script, "_worker", "--spec", str(specfile)],
                                               cwd=str(Path(script).parent), env=env, stdout=stream,
                                               stderr=subprocess.STDOUT, **flags)
                active.append((process, spec, logfile))
                print(f"[START {phase}] {spec['job_id']} pid={process.pid} | log={logfile}", flush=True)
            for process, spec, logfile in list(active):
                code = process.poll()
                if code is None:
                    continue
                # A global integrity failure still aborts; a local worker failure does not.
                inventory.refresh()
                job_id = spec['job_id']
                active.remove((process, spec, logfile))
                result = None
                if code == 0:
                    try:
                        result = read_json(spec['worker_result'])
                        if not (isinstance(result, dict) and result.get('job_id') == job_id
                                and result.get('phase') == phase and result.get('status') == 'COMPLETE'):
                            result = None
                    except (OSError, ValueError, TypeError):
                        result = None
                if result is not None and inventory.chain_count(spec) == len(S.STAGES):
                    results[job_id] = result
                    failed.pop(job_id, None)
                    print(f"[COMPLETE {phase}] {job_id} | chains {len(results)}/{len(specs)}", flush=True)
                    continue
                B._sp_stop_processes([process])  # Clean only this failed worker's descendants.
                failure = dict(job_id=job_id, exit_code=code, log=str(logfile),
                               attempt=attempts[job_id], verified_stages=inventory.chain_count(spec))
                failed[job_id] = failure
                print(f"[WORKER FAILED; OTHERS CONTINUE] {job_id} exit={code} | {logfile}", flush=True)
                if import_failure(logfile) and not launches_blocked:
                    ok, probe_log = probe_environment(settings, inventory.design)
                    print('[ENVIRONMENT RECHECK] ' + probe_log, flush=True)
                    if not ok:
                        launches_blocked = True
                        print('[ENVIRONMENT BLOCK] No new workers will start. Active workers may finish.', flush=True)
                    elif attempts[job_id] == 1:
                        index = next(i for i, original in enumerate(specs) if original['job_id'] == job_id)
                        pending.append((index, spec))  # One bounded import-only retry, after queued chains.
                        print(f'[RETRY QUEUED] {job_id} (one retry after successful fresh-process import check)',
                              flush=True)
                session.update(failed_workers=list(failed.values()), launches_blocked=launches_blocked)
                guarded_write(session_path, session, guard)
            if launches_blocked and not active:
                break
            if pending and not active:
                require(any(all(Path(p).is_file() for p in s.get("ready_paths", [])) for _, s in pending),
                        "Unmet worker dependencies; no job can start")
            now = time.monotonic()
            if now - last_print >= interval or not (pending or active):
                summary = inventory.refresh()
                elapsed = now - started
                print(f"\n[PROGRESS {phase}] verified stages {summary['verified_stages']}/{summary['total_stages']} | "
                      f"chains {summary['complete_chains']}/{summary['total_chains']} | active {len(active)} | "
                      f"queued {len(pending)} | elapsed {B._sp_duration(elapsed)}", flush=True)
                print(f"  Newly completed since recovery {inventory.count - baseline}; "
                      f"reused on entry {baseline}. ETA omitted because this is a resumed run.", flush=True)
                telemetry = B._sp_telemetry(settings)
                resources = []
                if telemetry.get("gpu_util_percent") is not None:
                    resources.append(f"GPU {telemetry['gpu_util_percent']:.0f}%")
                if telemetry.get("gpu_used_mib") is not None:
                    resources.append(f"VRAM {telemetry['gpu_used_mib'] / 1024:.1f} GiB")
                if telemetry.get("available_ram_gib") is not None:
                    resources.append(f"RAM available {telemetry['available_ram_gib']:.1f} GiB")
                if resources:
                    print("  " + " | ".join(resources), flush=True)
                states = []
                for _, spec, logfile in active:
                    state = monitor.read(spec, inventory.chain_count(spec))
                    states.append(dict(state, job_id=spec["job_id"], log_path_available=logfile.is_file()))
                    detail = f"  {spec['job_id']} | {state.get('stage', '-')} | {state.get('status', 'STARTING')}"
                    if state.get("epoch") is not None:
                        detail += f" | epoch {state['epoch']}/{state.get('max_epochs', '?')}"
                    if not state["status_file_available"]:
                        detail += " | status unavailable (last observation shown)"
                    if not logfile.is_file():
                        detail += " | log path unavailable; existing stdout cannot be reattached"
                    print(detail, flush=True)
                guarded_write(out / f"progress_{phase}.json",
                              dict(phase=phase,
                                   status="RUNNING" if pending or active else ("FAILED" if failed else "COMPLETE"),
                                   completed_stages=inventory.count, total_stages=len(specs) * 3,
                                   completed_chains=summary["complete_chains"], total_chains=len(specs),
                                   active=states, queued_chains=len(pending), elapsed_seconds=elapsed,
                                   failed_workers=list(failed.values()), launches_blocked=launches_blocked,
                                   actual_parallel_chains=jobs,
                                   estimated_remaining_seconds=None, telemetry=telemetry,
                                   log_directory=str(logroot), recovery_version=RECOVERY_VERSION,
                                   completion_basis="verified canonical stage artifacts"), guard)
                last_print = now
            if active:
                time.sleep(0.5)
        inventory.refresh()
        require(not failed and not pending and inventory.count == len(specs) * len(S.STAGES),
                f'Recovery finished with {inventory.count}/{len(specs) * len(S.STAGES)} verified stages; '
                f'{len(failed)} failed and {len(pending)} queued chains. Healthy workers were allowed to finish. '
                f'Inspect {session_path}; rerun after fixing the reported error.')
        # Also update global progress when every chain was already complete and
        # the worker loop never ran. A previous crash may have left FAILED there.
        guarded_write(out / f"progress_{phase}.json",
                      dict(phase=phase, status="COMPLETE", completed_stages=inventory.count,
                           total_stages=len(specs) * 3, completed_chains=len(specs),
                           total_chains=len(specs), active=[], queued_chains=0,
                           elapsed_seconds=time.monotonic() - started,
                           estimated_remaining_seconds=None, log_directory=str(logroot),
                           recovery_version=RECOVERY_VERSION,
                           completion_basis="verified canonical stage artifacts"), guard)
        session.update(status="COMPLETE", final_verified_stages=inventory.count,
                       elapsed_seconds=time.monotonic() - started)
        guarded_write(session_path, session, guard)
        return [results[s["job_id"]] for s in specs]
    except BaseException as exc:
        session.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED", error=str(exc))
        # If the tree itself disappeared, do not manufacture a replacement OUT.
        try:
            guarded_write(out / f"progress_{phase}.json",
                          dict(phase=phase, status=session["status"], error=str(exc),
                               completed_stages=inventory.count, total_stages=len(specs) * 3,
                               completed_chains=sum(inventory.chain_count(s) == len(S.STAGES) for s in specs),
                               total_chains=len(specs), elapsed_seconds=time.monotonic() - started,
                               log_directory=str(logroot), recovery_version=RECOVERY_VERSION,
                               completion_basis="last verified canonical stage artifacts",
                               worker_cleanup="terminating this launcher's active process groups",
                               failed_workers=list(failed.values()), launches_blocked=launches_blocked,
                               actual_parallel_chains=jobs), guard)
            guarded_write(session_path, session, guard)
        except (OSError, RuntimeError):
            print("[OUTPUT GUARD] Could not safely write into the old output tree; no replacement was created.",
                  file=sys.stderr, flush=True)
        raise
    finally:
        B._sp_stop_processes([p for p, _, _ in active])
        if old_term is not None:
            signal.signal(signal.SIGTERM, old_term)


def load_original(path):
    path = Path(path).resolve()
    require(path.is_file(), f"Original Study 8 script is missing: {path}")
    spec = importlib.util.spec_from_file_location("study8_unchanged_recovery_target", path)
    require(spec is not None and spec.loader is not None, f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", choices=("inspect", "train_validate"), default=MODE)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--runner", type=Path, help="Unchanged original Study 8 script; defaults beside this file")
    parser.add_argument("--audit-output", type=Path, help="Optional diagnostic JSON path outside the output tree")
    parser.add_argument('--parallel-chains', type=int, default=PARALLEL_CHAINS,
                        help='Actual concurrent chains (1-8); original design jobs remains unchanged')
    return parser.parse_args()


def main():
    args = parse_args()
    require(1 <= args.parallel_chains <= MAX_PARALLEL_CHAINS, 'Use --parallel-chains between 1 and 8')
    root = args.root.expanduser().resolve()
    out = Path(args.out or root / "outputs/study8_cst_refinement_v1").expanduser().resolve()
    runner = Path(args.runner or root / "run_study8_cst_refinement.py").expanduser().resolve()
    run_stamp = stamp()
    diagnostic_path = Path(args.audit_output or root / f"study8_recovery_audit_{run_stamp}.json").absolute()
    require(out not in diagnostic_path.parents, "Keep the recovery audit outside the potentially damaged output tree")
    diagnostic = dict(recovery_version=RECOVERY_VERSION, stamp=run_stamp, output=str(out),
                      runner=str(runner), command=args.command, status="CHECKING",
                      minimum_expected_completed_stages=MIN_EXPECTED_COMPLETED_STAGES)
    try:
        guard = OutputGuard(out)
        design = read_json(out / "experiment_design.json")
        S = load_original(runner)
        require(S.own_code_hash() == design["own_code_hash"],
                "Original Study 8 code differs from the frozen design. Restore the exact original script; "
                "do not edit its hash or experiment_design.json.")
        require(design["base_code_hash"] == S.BASE_CODE_HASH and design["candidates"] == list(S.NEW_CANDIDATES),
                "The frozen candidate/base-engine definition differs")
        settings = dict(design["settings"])
        require(Path(settings["root"]).resolve() == root and Path(settings["out"]).resolve() == out,
                "Use the original project/output paths recorded in experiment_design.json")
        settings.setdefault("progress_interval", 15)
        settings["design_hash"] = S.obj_hash(design)
        B = S.configure_engine(S.load_base(settings["base_runner"]))
        require(B.source_files(root) == design["source_hashes"], "Original project training source changed")
        guard.watch(runner)
        guard.watch(settings["base_runner"])
        for relative in design["source_hashes"]:
            guard.watch(root / relative)
        live = active_workers(out, runner)
        diagnostic["live_workers"] = live
        require(not live, "Workers are still using this exact output tree: " +
                ", ".join(str(x["pid"]) for x in live) +
                ". Let them finish or stop their original run before recovery; do not run two writers.")
        inventory = ArtifactInventory(S, B, settings, design, guard)
        diagnostic.update(inventory.refresh(collect_errors=True, verbose=True))
        diagnostic.update(status="AUDIT_FAILED" if inventory.issues else "AUDIT_PASS",
                          original_design_hash=settings["design_hash"], original_code_hash=S.own_code_hash(),
                          original_code_checks_retained=True,
                          completed_stage_policy="reuse after full artifact and native dependency verification",
                          incomplete_stage_policy="retain folder and restart stage at epoch 1")
        save_json(diagnostic_path, diagnostic)
        print(f"\n[AUDIT] {inventory.count}/135 verified stages; "
              f"{diagnostic['complete_chains']}/45 complete chains; "
              f"{diagnostic['incomplete_stages']} incomplete stages; "
              f"{len(inventory.issues)} integrity problems.", flush=True)
        print(f"[AUDIT FILE] {diagnostic_path}", flush=True)
        if args.command == "inspect":
            require(not inventory.issues, "Some saved artifacts failed verification; see the audit JSON")
            return
        require(not inventory.issues, "Saved artifacts failed verification. Restore the affected files; "
                                      "the launcher will not delete completion markers or silently retrain those stages.")
        require(inventory.count >= MIN_EXPECTED_COMPLETED_STAGES,
                f"Only {inventory.count} completed stages verified, fewer than the logged "
                f"{MIN_EXPECTED_COMPLETED_STAGES}. Recovery stopped before training. Locate/restore the original "
                "output tree and inspect the audit JSON instead of restarting the whole study.")
        ok, probe_log = probe_environment(settings, design)
        diagnostic['environment_probe'] = probe_log
        print('[FRESH PROCESS ENVIRONMENT CHECK] ' + probe_log, flush=True)
        require(ok,
                'Fresh-process environment check failed. Repair the original environment before launching workers. No training started.')
        for relative in ("runtime_audit.json", "identity_roles.json", "dataset_manifest.csv",
                         "dataset_image_counts.csv"):
            guard.watch(out / relative)
        runtime_audit = read_json(out / "runtime_audit.json")
        require(runtime_audit["status"] == "PASS" and runtime_audit["design_hash"] == settings["design_hash"],
                "The existing runtime audit is missing, invalid or belongs to another design")
        require(S.obj_hash(read_json(out / "identity_roles.json")) == design["roles_hash"], "Identity roles changed")
        session = dict(version=RECOVERY_VERSION, stamp=run_stamp, original_runner=str(runner),
                       original_code_hash=S.own_code_hash(), original_design_hash=settings["design_hash"],
                       recovery_file=str(Path(__file__).resolve()), recovery_sha256=digest(__file__),
                       change_scope="scheduler, progress and diagnostics only; original workers unchanged",
                       frozen_jobs=settings["jobs"], requested_parallel_chains=args.parallel_chains, audit=diagnostic)
        original_configure = S.configure_engine

        def configure_with_recovery(engine):
            engine = original_configure(engine)
            original_runtime, original_lock = engine.init_runtime, engine.exclusive_launcher
            runtime = {}

            def init_runtime(current_settings):
                runtime["R"] = original_runtime(current_settings)
                return runtime["R"]

            @contextlib.contextmanager
            def exclusive_launcher(current_out):
                guard.check()
                with original_lock(current_out):
                    # The original lock's inode must survive as well as its held FD.
                    guard.watch(Path(current_out) / "launcher.lock")
                    require(not active_workers(current_out, runner),
                            "A live worker appeared before recovery obtained the launcher lock")
                    yield

            engine.init_runtime = init_runtime
            engine.exclusive_launcher = exclusive_launcher
            engine.run_parallel = lambda specs, current_settings, phase: run_recovery_scheduler(
                S, engine, specs, current_settings, phase, inventory, guard, runtime["R"], session)
            return engine

        S.configure_engine = configure_with_recovery
        original_export = S.export_results

        def export_with_recovery(current_settings):
            guard.check()
            path = original_export(current_settings)
            with zipfile.ZipFile(path, "a", compression=zipfile.ZIP_DEFLATED) as archive:
                archive.write(Path(__file__), "code/resume_study8_cst_refinement_v2.py")
            return path

        S.export_results = export_with_recovery
        argv = [str(runner), "train_validate"]
        for key in ("root", "out", "previous_out", "study7_out", "base_runner", "data_root", "device", "jobs"):
            argv.extend(["--" + key.replace("_", "-"), str(settings[key])])
        previous_argv = sys.argv
        try:
            sys.argv = argv
            S.main()  # Original audit, original manifest comparisons, unchanged workers and reports.
        finally:
            sys.argv = previous_argv
        guard.check()
        diagnostic.update(status="RECOVERY_COMPLETE", final_verified_stages=inventory.count)
        save_json(diagnostic_path, diagnostic)
    except BaseException as exc:
        diagnostic.update(status="INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "STOPPED",
                          error=str(exc))
        try:
            save_json(diagnostic_path, diagnostic)
            print(f"[RECOVERY STOPPED] {exc}\n[AUDIT FILE] {diagnostic_path}", file=sys.stderr, flush=True)
        except OSError:
            print(f"[RECOVERY STOPPED] {exc}\nCould not save the audit JSON.", file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    main()
