#!/usr/bin/env python3
"""COMPAG revision R5-M3: descriptive statistics of retained dorsal ROIs only.

Read-only analysis of data/S03..S07/{pool,support}/<identity>/<image>.
No raw videos, detector, encoder, checkpoints, training, CLAHE or augmentation.
The unit of the main descriptive summary is the fish within a session.
All stored image file entries are used (not treated as independent fish).

Requirements: numpy, Pillow, matplotlib. Python 3.10+.
Place this file in the project root and press Run in PyCharm, or use CLI.
Each run writes a new timestamped output folder. Strict inventory checks
prevent an incomplete dataset from silently producing publication tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import PIL
from PIL import Image

# ======================= PYCHARM SETTINGS =======================
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = PROJECT_ROOT / 'data'
OUTPUT_ROOT = PROJECT_ROOT / 'outputs' / 'revision_R5_M3_roi_statistics'
WORKERS = min(8, os.cpu_count() or 1)
EXPECTED_IDENTITIES = 311
EXPECTED_IMAGES_PER_SUBSET = 5
SHARPNESS_SIZE = 128  # fixed square resolution, independent of stored ROI size
# ===================== END PYCHARM SETTINGS =====================

SESSIONS = ('S03', 'S04', 'S05', 'S06', 'S07')
DISPLAY = dict(zip(SESSIONS, ('S1', 'S2', 'S3', 'S4', 'S5')))
DAYS = dict(zip(SESSIONS, (0, 29, 59, 101, 122)))
SUBSETS = ('pool', 'support')
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
# Fixed colors for sessions, not interpreted as good/bad performance.
COLORS = ('#3978A9', '#D8783C', '#4A7D79', '#8B6BA8', '#8B7544')
METRICS = (
    ('brightness', 'Brightness', 'Mean grayscale intensity (0--255)', 1),
    ('contrast', 'Contrast', 'Grayscale intensity SD (0--255)', 1),
    ('saturation_pct', 'Color saturation', 'Mean HSV saturation (%)', 1),
    ('laplacian_variance', 'Sharpness', 'Laplacian variance (intensity squared)', 1),
    ('width_px', 'Stored ROI width (px)', 'Width (px)', 1),
    ('height_px', 'Stored ROI height (px)', 'Height (px)', 1),
)
METRIC_KEYS = [m[0] for m in METRICS]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=DATA_ROOT)
    p.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    p.add_argument('--workers', type=int, default=WORKERS)
    p.add_argument('--expected-identities', type=int, default=EXPECTED_IDENTITIES)
    p.add_argument('--expected-per-subset', type=int, default=EXPECTED_IMAGES_PER_SUBSET)
    p.add_argument('--sharpness-size', type=int, default=SHARPNESS_SIZE)
    p.add_argument('--self-test', action='store_true', help='Run metric sanity checks; no dataset required.')
    a = p.parse_args()
    if min(a.workers, a.expected_identities, a.expected_per_subset) < 1:
        p.error('Worker, identity and per-subset counts must be positive.')
    if a.sharpness_size < 3:
        p.error('--sharpness-size must be at least 3.')
    return a


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def write_csv(path, rows, fields=None):
    if fields is None:
        if not rows:
            raise ValueError(f'No rows and no field names for {path.name}')
        fields = list(rows[0])
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            w.writerow({k: (format(v, '.10g') if isinstance(v, (float, np.floating)) else v)
                        for k, v in row.items()})


def scan_dataset(root, expected_ids, expected_per_subset):
    """Use direct image children of each identity directory, as in the repository."""
    records, problems = [], []
    id_sets, counts = {}, []
    if not root.is_dir():
        problems.append(f'Dataset root does not exist: {root}')
        return records, counts, problems
    for s in SESSIONS:
        for split in SUBSETS:
            directory = root / s / split
            if not directory.is_dir():
                problems.append(f'Missing directory: {s}/{split}')
                id_sets[(s, split)] = set()
                counts.append({'session': DISPLAY[s], 'dataset_session': s, 'subset': split,
                               'identity_folders': 0, 'image_files': 0})
                continue
            ids = sorted((p for p in directory.iterdir() if p.is_dir() and not p.name.startswith('.')),
                         key=lambda p: p.name)
            id_sets[(s, split)] = {p.name for p in ids}
            if len(ids) != expected_ids:
                problems.append(f'{s}/{split}: {len(ids)} identity folders; expected {expected_ids}')
            total = 0
            for folder in ids:
                images = sorted((p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS),
                                key=lambda p: p.name)
                if len(images) != expected_per_subset:
                    problems.append(f'{s}/{split}/{folder.name}: {len(images)} images; expected {expected_per_subset}')
                if any(p.is_dir() and not p.name.startswith('.') for p in folder.iterdir()):
                    problems.append(f'{s}/{split}/{folder.name}: unexpected nested folder; verify layout')
                for p in images:
                    records.append({'session': DISPLAY[s], 'dataset_session': s, 'elapsed_days': DAYS[s],
                                    'subset': split, 'identity': folder.name,
                                    'relative_path': p.relative_to(root).as_posix()})
                total += len(images)
            counts.append({'session': DISPLAY[s], 'dataset_session': s, 'subset': split,
                           'identity_folders': len(ids), 'image_files': total})
    reference = id_sets.get((SESSIONS[0], SUBSETS[0]), set())
    for (s, split), ids in id_sets.items():
        if ids != reference:
            missing, extra = sorted(reference - ids), sorted(ids - reference)
            problems.append(f'{s}/{split}: identity set differs from S03/pool; missing={missing}, extra={extra}')
    return records, counts, problems


def image_metrics(im, sharpness_size):
    """Use stored pixel orientation and RGB values, before any model preprocessing.

    Brightness/contrast: native PIL L (8-bit luma); contrast is pixel population SD.
    Saturation: native HSV S = (max(R,G,B)-min(R,G,B))/max(R,G,B), in percent.
    Sharpness: variance of a four-neighbour discrete Laplacian on a standardized
    square grayscale image, with no padding and the one-pixel boundary excluded.
    The fixed resize may distort aspect ratio; it is applied identically to all
    images and sharpness is only a combined image-detail proxy, not a blur measure.
    """
    width, height = im.size
    if width < 1 or height < 1:
        raise ValueError('Empty image')
    rgb = im.convert('RGB')
    gray = rgb.convert('L')
    y = np.asarray(gray, dtype=np.float32)
    a = np.asarray(rgb, dtype=np.uint8)
    hi = a.max(axis=2)
    lo = a.min(axis=2)
    sat = np.zeros(hi.shape, dtype=np.float32)
    np.divide(hi - lo, hi, out=sat, where=hi != 0)
    resized = np.asarray(gray.resize((sharpness_size, sharpness_size),
                                     resample=Image.Resampling.BILINEAR), dtype=np.float64)
    lap = (resized[1:-1, :-2] + resized[1:-1, 2:] + resized[:-2, 1:-1]
           + resized[2:, 1:-1] - 4.0 * resized[1:-1, 1:-1])
    return {'brightness': float(np.mean(y, dtype=np.float64)),
            'contrast': float(np.std(y, dtype=np.float64, ddof=0)),
            'saturation_pct': float(100.0 * np.mean(sat, dtype=np.float64)),
            'laplacian_variance': float(np.var(lap, ddof=0)),
            'width_px': int(width), 'height_px': int(height)}


def analyze_record(root, record, size):
    try:
        with Image.open(root / record['relative_path']) as im:
            if getattr(im, 'n_frames', 1) != 1:
                raise ValueError('Expected single-frame stored ROI image')
            # Preserve file orientation and pixel dimensions; do not apply EXIF rotation.
            im.load()
            row = {**record, 'source_mode': im.mode, **image_metrics(im, size)}
        if not all(np.isfinite(row[k]) for k in METRIC_KEYS):
            raise ValueError('Non-finite image statistic')
        return row, None
    except Exception as exc:
        return None, {**record, 'error': f'{type(exc).__name__}: {exc}'}


def aggregate_fish(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row['dataset_session'], row['identity'])].append(row)
    fish = []
    for (s, ident), group in sorted(groups.items()):
        count = Counter(r['subset'] for r in group)
        result = {'session': DISPLAY[s], 'dataset_session': s, 'elapsed_days': DAYS[s],
                  'identity': ident, 'n_images': len(group), 'n_pool': count['pool'],
                  'n_support': count['support']}
        result.update({k: float(np.mean([r[k] for r in group])) for k in METRIC_KEYS})
        fish.append(result)
    return fish


def describe(values):
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError('Empty or non-finite statistic array')
    q1, median, q3 = np.percentile(arr, [25, 50, 75], method='linear')
    return {'n': int(arr.size), 'mean': float(arr.mean()),
            'sample_sd': float(arr.std(ddof=1)) if arr.size > 1 else None,
            'min': float(arr.min()), 'q1': float(q1), 'median': float(median),
            'q3': float(q3), 'max': float(arr.max())}


def summaries(fish, images):
    main, dimensions = [], []
    for s in SESSIONS:
        f = [r for r in fish if r['dataset_session'] == s]
        im = [r for r in images if r['dataset_session'] == s]
        base = {'session': DISPLAY[s], 'dataset_session': s, 'elapsed_days': DAYS[s],
                'n_fish': len(f), 'n_roi_files': len(im)}
        for key in METRIC_KEYS:
            main.append({**base, 'metric': key, 'unit_of_summary': 'fish_mean',
                         **describe([r[key] for r in f])})
        for key in ('width_px', 'height_px'):
            dimensions.append({**base, 'metric': key, 'unit_of_summary': 'stored_roi_file',
                               **describe([r[key] for r in im])})
    return main, dimensions


def fmt_cell(row, digits=1):
    return (f"{row['median']:.{digits}f} "
            f"[{row['q1']:.{digits}f}, {row['q3']:.{digits}f}]")


def table_outputs(out, summary, dimensions, size, n_fish, per_subset):
    lookup = {(r['dataset_session'], r['metric']): r for r in summary}
    labels = {'brightness': 'Brightness (0--255)', 'contrast': 'Contrast (0--255)',
              'saturation_pct': 'Saturation (%)', 'laplacian_variance': 'Sharpness (Laplacian var.)',
              'width_px': 'Stored ROI width (px)', 'height_px': 'Stored ROI height (px)'}
    rows = [('Individuals', [str(n_fish)] * 5),
            ('ROI file entries', [f'{n_fish * per_subset * 2:,}'] * 5)]
    for key, _, _, digits in METRICS:
        rows.append((labels[key], [fmt_cell(lookup[(s, key)], digits) for s in SESSIONS]))
    write_csv(out / 'Table_R5_M3_session_statistics.csv',
              [{'Characteristic': label, **dict(zip(DISPLAY.values(), values))} for label, values in rows])
    lines = [r'\begin{table*}[!htbp]', r'\centering',
             r'\caption{Descriptive image characteristics of retained dorsal ROIs across recording sessions.',
             f'Image-level measurements were averaged within each fish and session ({per_subset * 2} ROI file entries per fish).',
             r'Values are medians [first, third quartiles] across fish. Brightness, contrast, saturation,',
             f'and stored ROI dimensions were measured before model preprocessing; sharpness was measured',
             rf'after bilinear resizing of grayscale ROIs to ${size}\times{size}$ pixels.',
             r'These descriptive measures characterize combined appearance variation, not its individual causes.}',
             r'\label{tab:supp_roi_session_statistics}', r'\scriptsize',
             r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{lccccc}', r'\toprule',
             r'Characteristic & S1 & S2 & S3 & S4 & S5 \\', r'\midrule']
    for label, values in rows:
        # Stack median and quartiles to keep five session columns print-width safe.
        cells = []
        for value in values:
            if ' [' in value:
                median, interval = value.split(' [', 1)
                cells.append(r'\shortstack{' + median + r'\\{}[' + interval + '}')
            else:
                cells.append(value)
        lines.append(label.replace('%', r'\%') + ' & ' + ' & '.join(cells) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table*}', '']
    (out / 'Table_R5_M3_session_statistics.tex').write_text('\n'.join(lines), encoding='utf-8')
    # Separate image-file summary for the stored-ROI-size component of R2-5.
    dl = {(r['dataset_session'], r['metric']): r for r in dimensions}
    rows2 = []
    for s in SESSIONS:
        row = {'session': DISPLAY[s], 'dataset_session': s,
               'n_roi_files': dl[(s, 'width_px')]['n_roi_files']}
        for key in ('width_px', 'height_px'):
            stat = dl[(s, key)]
            row[key + '_median_q1_q3'] = fmt_cell(stat)
            row[key + '_range'] = f"{stat['min']:.0f}--{stat['max']:.0f}"
        rows2.append(row)
    write_csv(out / 'Table_R2_5_stored_ROI_dimensions.csv', rows2)
    tex = [r'\begin{table}[!htbp]', r'\centering',
           r'\caption{Pixel dimensions of the stored dorsal ROI files, measured before any',
           r'resizing in this analysis. Entries are median [Q1, Q3] and full range across ROI files.}',
           r'\label{tab:supp_stored_roi_dimensions}', r'\scriptsize',
           r'\begin{tabular}{lcc}', r'\toprule', r'Session & Width (px) & Height (px) \\', r'\midrule']
    for row in rows2:
        tex.append(f"{row['session']} & {row['width_px_median_q1_q3']} ({row['width_px_range']}) & "
                   f"{row['height_px_median_q1_q3']} ({row['height_px_range']})" + r' \\')
    tex.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    (out / 'Table_R2_5_stored_ROI_dimensions.tex').write_text('\n'.join(tex), encoding='utf-8')


def make_figure(fish, out, size):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgba
    plt.rcParams.update({'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                         'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.8, 'savefig.facecolor': 'white'})
    fig, axes = plt.subplots(3, 2, figsize=(7.1, 7.3), layout='constrained')
    # Stable fish-specific jitter across panels and sessions; points are descriptive.
    ids = sorted({r['identity'] for r in fish})
    rng = np.random.default_rng(42)
    jitter = dict(zip(ids, np.clip(rng.normal(0, .057, len(ids)), -.17, .17)))
    for index, (key, title, ylabel, _) in enumerate(METRICS):
        ax = axes.flat[index]
        if key == 'laplacian_variance':
            ylabel = f'Laplacian variance at {size} x {size}'
        for pos, (s, color) in enumerate(zip(SESSIONS, COLORS), 1):
            rows = [r for r in fish if r['dataset_session'] == s]
            values = np.asarray([r[key] for r in rows])
            x = np.asarray([pos + jitter[r['identity']] for r in rows])
            ax.scatter(x, values, s=8, c=color, alpha=.25, linewidths=0,
                       rasterized=True, zorder=2)
            ax.boxplot(values, positions=[pos], widths=.48, showfliers=False,
                       whis=1.5, patch_artist=True, manage_ticks=False,
                       boxprops={'facecolor': to_rgba(color, .12), 'edgecolor': '#303030', 'linewidth': 1.0},
                       medianprops={'color': color, 'linewidth': 1.65},
                       whiskerprops={'color': '#303030', 'linewidth': .85},
                       capprops={'color': '#303030', 'linewidth': .85}, zorder=3)
        ax.set_title(f'({chr(97 + index)}) {title}', loc='left', fontweight='semibold', pad=7)
        ax.set_ylabel(ylabel.replace('--', '-'))
        ax.set_xticks(range(1, 6), [f'{DISPLAY[s]}\n{DAYS[s]} d' for s in SESSIONS])
        ax.set_xlim(.5, 5.5)
        ax.grid(axis='y', color='#dedede', linewidth=.55, alpha=.8, zorder=0)
        ax.set_axisbelow(True)
        # Do not clip observations or choose limits to exaggerate differences.
        if key in {'brightness', 'contrast', 'saturation_pct', 'laplacian_variance', 'width_px', 'height_px'}:
            bottom, top = ax.get_ylim()
            if bottom < 0:
                ax.set_ylim(bottom=0, top=top)
        ax.tick_params(length=3, width=.7)
    fig.savefig(out / 'Fig_R5_M3_roi_session_statistics.pdf')
    fig.savefig(out / 'Fig_R5_M3_roi_session_statistics.png', dpi=600)
    plt.close(fig)


def methods_text(out, size, n, per_subset):
    text = f"""ROI-only descriptive analysis (R5-M3)

The analysis used all {n * per_subset * 2 * len(SESSIONS):,} stored dorsal ROI file entries from the five recording sessions (S03--S07, displayed as S1--S5), including both the pool and support subsets. Each session contains {n} identities and {per_subset * 2} ROI file entries per identity. Images were decoded as RGB using Pillow, without applying EXIF rotation, CLAHE, model normalization or augmentation. Brightness and contrast were measured on the native stored grayscale images (Pillow L, 8-bit intensity, mean and population pixel standard deviation, respectively). Mean HSV saturation was computed as 100*(max(R,G,B)-min(R,G,B))/max(R,G,B), with zero saturation for black pixels. Sharpness was characterized by the variance of the four-neighbour discrete Laplacian of grayscale ROIs bilinearly resized to {size} x {size} pixels, excluding the one-pixel boundary. All other statistics were measured before resizing in this analysis. Stored ROI width and height were recorded in pixels; these equal the original extracted ROI sizes only if the stored files were not previously resized.

For each characteristic, image-level measurements were averaged within each fish and session. The session summary reports the median and first and third quartiles (linear percentile interpolation) across fish; the machine-readable output also includes means, sample SDs, and ranges. All file entries were retained rather than deduplicated or resampled; frames from the same recording are correlated and are not treated as independent fish. The supplementary boxplots show individual fish means, medians, quartiles and 1.5-IQR whiskers, with all observations shown as jittered points. The additional stored ROI dimension summary describes individual ROI file entries (not independent observations).

These statistics describe the retained, manually selected and quality-screened ROIs, not the distribution of all raw video frames. Brightness, contrast, saturation and Laplacian variance may reflect combined biological appearance, acquisition, spatial resolution, image selection and ROI extraction effects. The fixed square resize for sharpness can alter aspect ratio, and Laplacian variance is a proxy for image detail, not an isolated blur measurement. The statistics do not identify individual causal effects of illumination, reflections, suspended particles, pose or growth. No hypothesis tests, model selection, training or causal claims are made.
"""
    (out / 'methods_and_interpretation.txt').write_text(text, encoding='utf-8')
    caption = (f"Descriptive image characteristics of stored dorsal ROIs across the five recording sessions. "
               f"Each point represents the mean of {per_subset * 2} ROI file entries for one fish in one session (n = {n} fish per session). "
               "Boxes show the median and interquartile range; whiskers extend to observations within 1.5 times the interquartile range. "
               f"Sharpness is the variance of the Laplacian after common {size} x {size} pixel resizing; other measurements use stored ROI pixels before model preprocessing. "
               "The descriptors characterize combined appearance differences, not independent causes.\n")
    (out / 'figure_caption.txt').write_text(caption, encoding='utf-8')


def self_test():
    flat = Image.new('RGB', (32, 24), (100, 100, 100))
    a = image_metrics(flat, 128)
    assert a['brightness'] == 100 and a['contrast'] == 0 and a['saturation_pct'] == 0
    assert a['laplacian_variance'] == 0 and a['width_px'] == 32 and a['height_px'] == 24
    red = image_metrics(Image.new('RGB', (17, 19), (255, 0, 0)), 128)
    assert red['saturation_pct'] == 100 and red['contrast'] == 0
    assert red['laplacian_variance'] == 0
    black = image_metrics(Image.new('RGB', (6, 8)), 128)
    assert black['saturation_pct'] == 0 and black['brightness'] == 0
    checker = ((np.indices((128, 128)).sum(axis=0) % 2) * 255).astype(np.uint8)
    c = image_metrics(Image.fromarray(checker), 128)
    assert np.isclose(c['brightness'], 127.5) and np.isclose(c['contrast'], 127.5)
    assert np.isclose(c['laplacian_variance'], 1020.0 ** 2)
    d = describe([1, 2, 3, 4])
    assert d['median'] == 2.5 and d['q1'] == 1.75 and d['q3'] == 3.25
    print('SELF-TEST PASSED: brightness, contrast, saturation, sharpness, dimensions and quartiles.')


def main():
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    t0 = time.monotonic()
    root = args.data_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    # Never write inside the dataset.
    if output_root == root or root in output_root.parents:
        raise SystemExit('Output directory must not be inside the dataset root.')
    out = output_root / datetime.now().strftime('run_%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    manifest = {'status': 'RUNNING', 'dataset_root': str(root), 'output_dir': str(out),
                'sessions': [{'dataset_session': s, 'session': DISPLAY[s], 'elapsed_days': DAYS[s]} for s in SESSIONS],
                'subsets': list(SUBSETS), 'expected_identities': args.expected_identities,
                'expected_per_subset': args.expected_per_subset, 'sharpness_size': args.sharpness_size,
                'workers': args.workers, 'python': platform.python_version(),
                'numpy': np.__version__, 'pillow': PIL.__version__,
                'selection': 'all stored file entries; no content deduplication',
                'interpretation': 'descriptive ROI-only analysis; no causal claims'}
    manifest_path = out / 'run_manifest.json'
    write_json(manifest_path, manifest)
    print(f'[DATA] {root}\n[OUT]  {out}', flush=True)
    try:
        records, inventory, problems = scan_dataset(root, args.expected_identities, args.expected_per_subset)
        write_json(out / 'inventory.json', {'counts': inventory, 'problems': problems, 'file_entries': len(records)})
        write_csv(out / 'inventory.csv', inventory,
                  ['session', 'dataset_session', 'subset', 'identity_folders', 'image_files'])
        if problems:
            print(f'[ERROR] Inventory has {len(problems)} issue(s); see inventory.json.', file=sys.stderr)
            for message in problems[:12]:
                print(f'  {message}', file=sys.stderr)
            manifest.update(status='FAILED_INVENTORY', inventory_issues=len(problems))
            return 2
        for row in inventory:
            print(f"[CHECK] {row['dataset_session']} {row['subset']:7s} | "
                  f"{row['identity_folders']} fish | {row['image_files']:,} ROI files", flush=True)
        print(f'[PROCESS] {len(records):,} ROI file entries; {args.workers} CPU workers', flush=True)
        images, errors = [], []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            results = executor.map(lambda r: analyze_record(root, r, args.sharpness_size), records)
            for index, (row, error) in enumerate(results, 1):
                if row is not None:
                    images.append(row)
                else:
                    errors.append(error)
                if index % 500 == 0 or index == len(records):
                    print(f'[PROGRESS] {index:,}/{len(records):,} ({index / len(records):.1%}) | '
                          f'{len(errors)} decode errors | {time.monotonic() - t0:.1f} s', flush=True)
        fields = list(records[0]) + ['source_mode'] + METRIC_KEYS
        write_csv(out / 'roi_image_statistics.csv', images, fields)
        write_csv(out / 'image_read_errors.csv', errors, list(records[0]) + ['error'])
        manifest.update(n_read=len(images), n_errors=len(errors),
                        source_modes=dict(Counter(r['source_mode'] for r in images)))
        if errors:
            manifest.update(status='FAILED_DECODE')
            print(
                '[ERROR] Some ROI files could not be decoded. Publication tables/figures not generated. See image_read_errors.csv.',
                file=sys.stderr)
            return 3
        fish = aggregate_fish(images)
        expected = args.expected_identities * len(SESSIONS)
        if len(fish) != expected or any(r['n_images'] != 2 * args.expected_per_subset for r in fish):
            raise RuntimeError('Fish-level count mismatch after verified image decoding')
        write_csv(out / 'fish_session_statistics.csv', fish)
        summary, dims = summaries(fish, images)
        write_csv(out / 'session_summary_long.csv', summary)
        write_csv(out / 'stored_roi_dimensions_long.csv', dims)
        table_outputs(out, summary, dims, args.sharpness_size, args.expected_identities, args.expected_per_subset)
        methods_text(out, args.sharpness_size, args.expected_identities, args.expected_per_subset)
        make_figure(fish, out, args.sharpness_size)
        import matplotlib
        manifest.update(status='COMPLETE', n_fish_session_rows=len(fish), matplotlib=matplotlib.__version__,
                        outputs=sorted(p.name for p in out.iterdir()))
        print('\n[RESULT] Session statistics: median [Q1, Q3] across fish means')
        for s in SESSIONS:
            print(f"  {DISPLAY[s]} ({s}, {DAYS[s]} d) | " + ' | '.join(
                f"{r['metric']}={fmt_cell(r)}" for r in summary if r['dataset_session'] == s))
        print(f'\n[COMPLETE] {out}', flush=True)
        return 0
    except Exception as exc:
        manifest.update(status='FAILED', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        manifest['elapsed_seconds'] = round(time.monotonic() - t0, 3)
        write_json(manifest_path, manifest)


if __name__ == '__main__':
    sys.exit(main())
