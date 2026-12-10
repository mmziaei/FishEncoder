#!/usr/bin/env python3
"""Read-only benchmark of the locked FishEncoder using the v2 runner.

Place beside run_encoder_selection_three_seeds_v2.py. Uses a verified
existing checkpoint; never trains or modifies the frozen experiment.
MAC estimate covers Conv2d and Linear only (one MAC = two FLOPs).
"""
from pathlib import Path
import argparse
import csv
import json
import statistics
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', type=Path, default=Path('outputs/encoder_selection_three_seeds_v2'))
    p.add_argument('--output', type=Path, default=Path('outputs/locked_s8_efficiency'))
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--warmup', type=int, default=50)
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--repeats', type=int, default=10)
    args = p.parse_args()
    if min(args.warmup, args.iterations, args.repeats) < 1:
        p.error('All repetition counts must be positive')
    import run_encoder_selection_three_seeds_v2 as runner
    root = Path(runner.__file__).resolve().parent
    exp = args.experiment.resolve()
    out = args.output.resolve()
    if out == exp or exp in out.parents:
        raise RuntimeError('Write results outside the locked experiment directory.')
    design = runner.readj(exp / 'experiment_design.json')
    lock = runner.readj(exp / 'selection_lock.json')
    runner.need(lock['design_sha256'] == runner.sha(exp / 'experiment_design.json'), 'Design hash mismatch')
    runner.need(lock['validation_raw_sha256'] == runner.sha(exp / 'reports/validation/raw.csv'), 'Validation evidence hash mismatch')
    runner.need(lock['primary'] == 's8_mixstyle_gem_bn', 'Unexpected locked encoder')
    runner.need(design['fast_s8'] is True, 'Experiment did not use optimized S8')
    runner.need(design['script_sha256'] == runner.sha(runner.__file__), 'Runner source hash mismatch')
    settings = dict(root=str(root), out=str(exp), data=design['data'], prior=design['prior'],
                    device=args.device, threads=design['threads'], cache_gib=design['cache_gib'],
                    train_workers=design['training_workers'], eval_workers=design['eval_workers'])
    runner.verify_sources(settings)
    # Use one predetermined checkpoint, not a checkpoint selected by test results.
    candidates = [r for r in design['execution_jobs'] if r['variant'] == lock['primary']
                  and r['seed'] == 42 and r['source_session'] == 'S03' and r['fold'] == 1]
    runner.need(len(candidates) == 1, 'Expected one predetermined checkpoint')
    job = candidates[0]
    rt = runner.runtime(settings)
    torch, pst, ab, s8, dev, runtime_info = rt
    info = runner.checkpoint_info(settings, job, rt)
    runner.need(info == lock['checkpoints'][job['relative_dir']], 'Checkpoint differs from validation lock')
    m, ck, cfg = runner.checkpoint_info(settings, job, rt, load=True)
    del ck
    m = m.float().eval()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    x = torch.randn(1, 3, 128, 128, device=dev, dtype=torch.float32)
    named_params = list(m.named_parameters())
    registered = sum(v.numel() for _, v in named_params)
    trainable = sum(v.numel() for _, v in named_params if v.requires_grad)
    calls = []
    active = set()
    hooks = []
    param_names = {id(v): n for n, v in named_params}

    def hook(name):
        def record(mod, inputs, result):
            own = [param_names[id(v)] for v in mod.parameters(recurse=False) if id(v) in param_names]
            active.update(own)
            macs = 0
            if isinstance(mod, torch.nn.Conv2d):
                macs = result.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
            elif isinstance(mod, torch.nn.Linear):
                macs = result.numel() * mod.in_features
            calls.append(dict(module=name, kind=type(mod).__name__, macs=int(macs),
                              own_parameters=sum(v.numel() for v in mod.parameters(recurse=False)),
                              output_shape=str(tuple(result.shape)) if torch.is_tensor(result) else '',
                              own_parameter_names=';'.join(own)))
        return record

    for name, mod in m.named_modules():
        hooks.append(mod.register_forward_hook(hook(name)))
    try:
        with torch.no_grad():
            embedding = m(x)
    finally:
        for h in hooks:
            h.remove()
    runner.need(tuple(embedding.shape) == (1, 512), 'Expected normalized 512-D retrieval output')
    runner.need(torch.allclose(embedding.norm(dim=1), torch.ones(1, device=dev), atol=1e-5), 'Embedding not normalized')
    runner.need(not any(row['module'].startswith('classifier') for row in calls), 'Classifier executed')
    # Cross-check parameter participation via the differentiable embedding graph.
    original_flags = [v.requires_grad for _, v in named_params]
    try:
        for _, v in named_params:
            v.requires_grad_(True)
        z = m(x)
        grads = torch.autograd.grad((z * torch.randn_like(z)).sum(), [v for _, v in named_params], allow_unused=True)
        dependent = {n for (n, _), g in zip(named_params, grads) if g is not None}
        del grads, z
    finally:
        for (_, v), flag in zip(named_params, original_flags):
            v.requires_grad_(flag)
    executed = sum(v.numel() for n, v in named_params if n in dependent)
    hook_count = sum(v.numel() for n, v in named_params if n in active)
    macs = sum(row['macs'] for row in calls)
    runner.need(macs > 0 and 0 < executed < registered, 'Invalid active path')
    runner.need(not any(n.startswith('classifier') for n in dependent), 'Classifier contributes to embedding')
    out.mkdir(parents=True, exist_ok=True)
    def write_csv(name, rows):
        with (out / name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    write_csv('executed_modules.csv', calls)
    write_csv('parameter_participation.csv', [dict(name=n, parameters=v.numel(),
                module_called=n in active, embedding_dependency=n in dependent) for n, v in named_params])
    def sync(): torch.cuda.synchronize(dev)
    def benchmark(fn, warmup, iterations, repeats):
        values = []
        with torch.inference_mode():
            for _ in range(warmup): fn()
            sync()
            for _ in range(repeats):
                sync(); start = time.perf_counter()
                for _ in range(iterations): fn()
                sync(); values.append((time.perf_counter() - start) * 1000 / iterations)
        return dict(mean_ms=statistics.mean(values), sd_ms=statistics.stdev(values) if len(values)>1 else 0.,
                    repeat_mean_ms=values, warmup=warmup, iterations_per_repeat=iterations, repeats=repeats)
    del embedding
    torch.cuda.empty_cache(); sync()
    baseline = torch.cuda.memory_allocated(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    latency = benchmark(lambda: m(x), args.warmup, args.iterations, args.repeats)
    peak = torch.cuda.max_memory_allocated(dev)
    q = torch.nn.functional.normalize(torch.randn(5, 512, device=dev), dim=1)
    gallery = torch.nn.functional.normalize(torch.randn(1555, 512, device=dev), dim=1)
    centers = torch.nn.functional.normalize(torch.randn(311, 512, device=dev), dim=1)
    search = {
        'individual_gallery_top5': benchmark(lambda: torch.topk(q @ gallery.T, k=5, dim=1), 100, 1000, args.repeats),
        'centroid_gallery_five_query_fusion': benchmark(lambda: torch.argmax((q @ centers.T).mean(dim=0)), 100, 1000, args.repeats)
    }
    result = dict(architecture=lock['primary'], checkpoint=job['folder'], checkpoint_sha256=info['checkpoint_sha256'],
        design_sha256=lock['design_sha256'], selection_lock_sha256=runner.sha(exp/'selection_lock.json'),
        runtime=runtime_info, input_shape=list(x.shape), precision='FP32, TF32 disabled',
        registered_parameters=registered, requires_grad_parameters=trainable,
        embedding_dependency_parameters=executed, called_module_parameters=hook_count,
        called_only_parameter_names=sorted(active-dependent), dependency_only_parameter_names=sorted(dependent-active),
        conv_linear_macs=macs, conv_linear_gmacs=macs/1e9, conv_linear_gflops_2_per_mac=2*macs/1e9,
        complexity_note='Conv2d and Linear MAC estimate only; excludes normalization, pooling, activations, bias additions and other elementwise operations. Parameter dependency uses autograd; module-call list is an independent execution cross-check.',
        encoder_latency=latency, throughput_rois_per_second=1000/latency['mean_ms'],
        peak_allocated_gib=peak/2**30, allocated_before_benchmark_gib=baseline/2**30,
        incremental_peak_gib=(peak-baseline)/2**30, gallery_search=search,
        timing_note='Synthetic preallocated GPU inputs; synchronized repeat means. No detection, transfer, preprocessing or other pipeline overhead. Search uses synthetic normalized precomputed embeddings.')
    (out/'model_complexity.json').write_text(json.dumps(result, indent=2))
    write_csv('inference_latency.csv', [dict(mean_ms=latency['mean_ms'], sd_ms=latency['sd_ms'],
        throughput_rois_per_second=result['throughput_rois_per_second'], peak_allocated_gib=result['peak_allocated_gib'])])
    write_csv('gallery_search_latency.csv', [dict(method=k, mean_ms=v['mean_ms'], sd_ms=v['sd_ms']) for k,v in search.items()])
    print(json.dumps(result, indent=2))
    print('Saved:', out)

if __name__ == '__main__':
    main()
