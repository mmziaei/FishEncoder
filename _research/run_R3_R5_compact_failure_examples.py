#!/usr/bin/env python3
"""Compact, reproducible matched retrieval-example exporter for the V9 analysis.

Uses V9 failure_case_candidates_93d.csv and original ROI files. No inference,
training, checkpoint selection or modification of the original data. Fixed
S04 -> S07 (paper S2 -> S5, 93 d), fixed seed 42. A candidate is one real
image-level query and both original top-ranked gallery images. Selection is
illustrative, not a population estimate. All ROI quality filters are for display.

Examples:
  python run_R3_R5_compact_failure_examples.py --num-outputs 3
  python run_R3_R5_compact_failure_examples.py --num-outputs 6 --cases-per-page 3
  python run_R3_R5_compact_failure_examples.py --num-outputs 4 --strict-near-zero
  python run_R3_R5_compact_failure_examples.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

# ========================== PYCHARM SETTINGS ==========================
PROJECT_ROOT = Path('/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2')
NUM_OUTPUTS = 3  # total distinct fish (NOT per category)
CASES_PER_PAGE = 4  # 1-4 rows per page
NEAR_ZERO = 0.02  # normalized centroid cosine-margin units
MIN_FILL = 0.80  # minimum fraction of panel occupied by original ROI
MAX_EXTREME = 0.20  # maximum nearly black/white pixel fraction per ROI
# ====================================================================
METHODS = ('PST', 'CST')
CATEGORIES = ('PST error corrected by CST', 'Both methods incorrect', 'New CST error')
LABELS = {CATEGORIES[0]: 'Recovered by CST', CATEGORIES[1]: 'Persistent failure', CATEGORIES[2]: 'New CST error'}
KEYS = ['source_session', 'query_session', 'seed', 'fold', 'identity', 'query_path']
COL_PATHS = ('query_path', 'top1_gallery_path_PST', 'top1_gallery_path_CST')
GOOD, BAD, NEUTRAL = '#0072B2', '#D55E00', '#666666'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=str) + '\n', encoding='utf-8')


def discover(args):
    root = Path(args.project_root).expanduser().resolve()
    v9 = Path(args.v9_dir or root / 'outputs/revision_P08_study8_replay_restricted_margins_v9').expanduser().resolve()
    data = Path(args.data_root or root / 'data').expanduser().resolve()
    if args.candidates:
        source = Path(args.candidates).expanduser().resolve()
    else:
        found = [v9 / name / 'failure_cases/failure_case_candidates_93d.csv' for name in
                 ('publication_figures', 'PROVISIONAL_REVIEW_REQUIRED')]
        found = [p for p in found if p.is_file()]
        require(len(found) == 1,
                'Expected one V9 candidate table. If missing or both publication and provisional folders exist, specify --candidates with the exact current CSV path. Found: ' + str(
                    found))
        source = found[0]
    require(source.is_file(), f'Missing candidate table: {source}')
    require(data.is_dir(), f'Missing original ROI data directory: {data}')
    base = Path(args.output_dir or root / 'outputs/revision_R3_R5_compact_failure_examples').expanduser().resolve()
    require(base != source.parent and source.parent not in base.parents,
            'Use an output directory separate from the V9 failure_cases directory.')
    return source, data, base


def original_path(root, rel):
    path = (root / str(rel)).resolve()
    require(root in path.parents and path.is_file(), f'Missing/out-of-root ROI: {rel}')
    return path


def open_roi(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert('RGB')


def load_candidates(source, args, synthetic=False):
    manifest_path = source.parent / 'failure_case_manifest.json'
    require(manifest_path.is_file(), f'Missing V9 provenance manifest: {manifest_path}')
    manifest = read_json(manifest_path)
    require(manifest.get('status') in ('EXPORTED', 'REVIEW_REQUIRED'), 'V9 failure export is not completed.')
    require(bool(manifest.get('synthetic', False)) == synthetic,
            'Synthetic input cannot be used for manuscript figures.')
    require((manifest.get('display_seed'), manifest.get('gap_days'), manifest.get('source_session'),
             manifest.get('query_session')) == (42, 93, 'S04', 'S07'), 'Unexpected V9 seed or temporal pair.')
    # The V9 manifest does not hash the entire candidate table. Verify the
    # original selected-index file and its agreement with candidate records.
    index_path = source.parent / 'FigS_failure_cases_index.csv'
    expected = manifest.get('files', {}).get(index_path.name)
    require(expected and index_path.is_file() and sha(index_path) == expected,
            'Original V9 primary-index hash verification failed.')
    dtypes = {'identity': str, 'top1_identity_PST': str, 'top1_identity_CST': str}
    df = pd.read_csv(source, dtype=dtypes)
    fields = ['image_rank1_correct', 'image_margin', 'centroid_margin', 'top1_identity', 'top1_gallery_path']
    required = KEYS + [f'{f}_{m}' for f in fields for m in METHODS]
    require(all(c in df for c in required), f'V9 candidate table lacks fields: {[c for c in required if c not in df]}')
    require(len(df) > 0 and not df[required].isna().any().any(), 'Empty or incomplete candidate table.')
    require(not df.duplicated(KEYS).any(), 'Duplicate matched query keys.')
    require(df.source_session.eq('S04').all() and df.query_session.eq('S07').all() and df.seed.eq(42).all(),
            'Candidate records do not match fixed 93-day pair / seed 42.')
    require(df.groupby('identity').fold.nunique().eq(1).all(), 'Fish repeated across test folds.')
    for m in METHODS:
        c = df[f'image_rank1_correct_{m}']
        require(c.isin([0, 1]).all(), 'Invalid image correctness field.')
        require((df[f'top1_identity_{m}'].eq(df.identity) == c.eq(1)).all(),
                'Top-1 predicted identity / correctness mismatch.')
        for field in ('image_margin', 'centroid_margin'):
            require(np.isfinite(df[f'{field}_{m}'].astype(float)).all(), 'Nonfinite margin.')
    if {'gallery_path_hash_PST', 'gallery_path_hash_CST'} <= set(df):
        require(df.gallery_path_hash_PST.eq(df.gallery_path_hash_CST).all(), 'PST and CST gallery hashes disagree.')
    if {'query_path_hash_PST', 'query_path_hash_CST'} <= set(df):
        require(df.query_path_hash_PST.eq(df.query_path_hash_CST).all(), 'PST and CST query hashes disagree.')
    old = pd.read_csv(index_path, dtype=dtypes)
    require(all(c in old for c in required) and len(old) > 0, 'V9 primary index lacks required columns.')
    check = old[required].merge(df[required], on=KEYS, how='left', suffixes=('_old', '_candidate'),
                                validate='one_to_one', indicator=True)
    require(check._merge.eq('both').all(), 'Original V9 selected rows not found in candidate table.')
    for f in set(required) - set(KEYS):
        a, b = check[f + '_old'], check[f + '_candidate']
        ok = np.allclose(a.astype(float), b.astype(float), atol=1e-10, rtol=0) if 'margin' in f else a.eq(b).all()
        require(ok, f'Candidate/index disagreement in {f}.')
    p, c = df.image_rank1_correct_PST.eq(1), df.image_rank1_correct_CST.eq(1)
    df['category'] = np.select([~p & c, ~p & ~c, p & ~c], CATEGORIES, default='Both correct')
    require(not df.category.eq('Both correct').any(), 'V9 failure candidates unexpectedly contain both-correct rows.')
    # Prefer the same three-seed scalar M used for Fig. 6 if available.
    avg = source.parent.parent / 'centroid_margins_seed_averaged.csv'
    if args.margin_csv:
        avg = Path(args.margin_csv).expanduser().resolve()
        require(avg.is_file(), f'Missing explicit margin CSV: {avg}')
    basis = 'seed_mean' if args.margin_basis == 'mean' or (args.margin_basis == 'auto' and avg.is_file()) else 'seed_42'
    if basis == 'seed_mean':
        require(avg.is_file(), 'Three-seed margin CSV not found; supply --margin-csv or use --margin-basis seed.')
        fish = pd.read_csv(avg, dtype={'identity': str})
        k = ['source_session', 'query_session', 'fold', 'identity']
        needed = k + ['PST', 'CST', 'n_seeds', 'margin_definition']
        require(set(needed) <= set(fish), 'Unexpected three-seed margin schema.')
        fish = fish[fish.source_session.eq('S04') & fish.query_session.eq('S07')][needed].copy()
        require(len(fish) == 311 or synthetic, 'Expected 311 held-out fish for this temporal pair.')
        require(fish.n_seeds.eq(3).all() and fish.margin_definition.eq(
            'normalized_centroid_cosine_margin').all() and not fish.duplicated(k).any(),
                'Invalid Fig. 6 three-seed margin table.')
        require(np.isfinite(fish[['PST', 'CST']].to_numpy(dtype=float)).all(), 'Nonfinite seed-mean margin.')
        df = df.merge(
            fish[k + ['PST', 'CST']].rename(columns={'PST': 'display_margin_PST', 'CST': 'display_margin_CST'}), on=k,
            how='left', validate='many_to_one')
        require(not df[['display_margin_PST', 'display_margin_CST']].isna().any().any(), 'Missing fish-level margins.')
    else:
        for m in METHODS:
            df[f'display_margin_{m}'] = df[f'centroid_margin_{m}']
        avg = None
    # Error category is always from actual image-level decisions, not M.
    ranks = []
    for _, row in df.iterrows():
        ranks.append(min(
            (abs(float(row[f'display_margin_{m}'])), abs(float(row[f'image_margin_{m}'])), m) for m in METHODS if
            row[f'image_rank1_correct_{m}'] == 0))
    df['selection_abs_M'] = [r[0] for r in ranks]
    df['selection_abs_m'] = [r[1] for r in ranks]
    df['selection_method'] = [r[2] for r in ranks]
    df['near_zero'] = df.selection_abs_M.le(args.near_zero)
    review = bool(manifest.get('review_required')) or manifest.get(
        'status') == 'REVIEW_REQUIRED' or 'PROVISIONAL_REVIEW_REQUIRED' in source.parts
    return df, manifest, basis, avg, review


def quality_audit(df, data, aspect, args):
    @lru_cache(maxsize=None)
    def inspect(rel):
        try:
            im = open_roi(original_path(data, rel))
            w, h = im.size
            ratio = w / h
            # For a single proportional contain, occupied area = ratio ratio.
            fill = min(ratio / aspect, aspect / ratio)
            # Conservative proxy for empty regions, not fish segmentation.
            px = np.asarray(im)
            dark = float((px.max(axis=2) <= 18).mean())
            white = float((px.min(axis=2) >= 250).mean())
            reasons = []
            if fill < args.min_fill: reasons.append('aspect_padding')
            if dark + white > args.max_extreme: reasons.append('extreme_pixel_fraction')
            if min(w, h) < args.min_short_side: reasons.append('small_roi')
            return (w, h, ratio, fill, dark, white, ';'.join(reasons))
        except (ValueError, OSError, ZeroDivisionError) as e:
            return (0, 0, 0., 0., 0., 0., 'unreadable:' + str(e))

    for label, col in zip(('query', 'PST', 'CST'), COL_PATHS):
        stats = [inspect(str(p)) for p in df[col]]
        for j, field in enumerate(('width', 'height', 'aspect', 'fill', 'dark', 'white', 'quality_reason')):
            df[f'{label}_{field}'] = [v[j] for v in stats]
    df['quality_ok'] = df[[f'{label}_quality_reason' for label in ('query', 'PST', 'CST')]].eq('').all(axis=1)
    df['min_panel_fill'] = df[[f'{label}_fill' for label in ('query', 'PST', 'CST')]].min(axis=1)
    print(
        f'[QUALITY] {int(df.quality_ok.sum())}/{len(df)} candidate query triplets pass; {inspect.cache_info().currsize} unique source ROIs inspected.')
    return df


def select(df, args):
    # One row per fish. Deterministic near-zero-first, then image margin and IDs.
    pool = df[df.quality_ok].copy()
    if args.strict_near_zero:
        pool = pool[pool.near_zero].copy()
    pool = pool.sort_values(['selection_abs_M', 'selection_abs_m', 'identity', 'fold', 'query_path'], kind='stable')
    chosen, used = [], set()

    def take(cat, near_only):
        t = pool[(pool.category == cat) & ~pool.identity.isin(used)]
        if near_only: t = t[t.near_zero]
        if t.empty or len(chosen) >= args.num_outputs: return False
        row = t.iloc[0];
        chosen.append(row);
        used.add(row.identity);
        return True

    # When N >= 3, attempt one per category. Scarce categories first avoid
    # consuming a fish required for a rarer category. With N < 3, use a
    # recovery then persistent failure. Prefer near-zero in each category.
    order = list(CATEGORIES) if args.num_outputs < 3 else sorted(CATEGORIES, key=lambda cat: (
        pool.loc[pool.category.eq(cat), 'identity'].nunique(), CATEGORIES.index(cat)))
    for cat in order:
        if len(chosen) < args.num_outputs:
            if not take(cat, True): take(cat, False)
    # Balanced additional rows: near-zero cases across categories first.
    for near_only in (True, False):
        while len(chosen) < args.num_outputs:
            before = len(chosen)
            for cat in CATEGORIES: take(cat, near_only)
            if len(chosen) == before: break
    chosen = pd.DataFrame(chosen, columns=df.columns)
    if len(chosen):
        chosen['category_order'] = chosen.category.map({c: i for i, c in enumerate(CATEGORIES)})
        chosen = chosen.sort_values(['category_order', 'selection_abs_M', 'identity', 'query_path'],
                                    kind='stable').reset_index(drop=True)
        chosen['example'] = np.arange(1, len(chosen) + 1)
        chosen['page'] = chosen.index // args.cases_per_page + 1
    require(chosen.identity.is_unique, 'Selected fish repeated.')
    counts = []
    for cat in CATEGORIES:
        a = df[df.category.eq(cat)];
        b = a[a.quality_ok];
        c = chosen[chosen.category.eq(cat)]
        counts.append(dict(category=cat, candidate_frames=len(a), candidate_fish=a.identity.nunique(),
                           quality_eligible_fish=b.identity.nunique(),
                           quality_eligible_near_zero_fish=b[b.near_zero].identity.nunique(), selected_fish=len(c),
                           selected_near_zero=int(c.near_zero.sum())))
    return chosen, pd.DataFrame(counts)


def make_page(rows, data, aspect, basis, review, synthetic, page, total, args):
    # All panels use a single dataset-wide aspect ratio and one contain step.
    # Show the true ROI without a pre-padded canvas or distorted scaling.
    width = 183.0;
    left = 2.8;
    gap = 3.2;
    col = (width - 2 * left - 2 * gap) / 3
    ih = col / aspect
    row_h = ih + 15.0
    height = 13.0 + len(rows) * row_h + 3.0
    plt.rcParams.update(
        {'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 8,
         'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor='white')

    def txt(x, y, s, **kw):
        return fig.text(x / width, y / height, s, **kw)

    if review or synthetic:
        txt(width - left, height - 1.0,
            'SYNTHETIC LAYOUT TEST' if synthetic else 'PROVISIONAL - archive review required', ha='right', va='top',
            fontsize=6, color=BAD)
    for j, title in enumerate(('Query (S5)', 'PST top-1 (S2)', 'CST top-1 (S2)')):
        txt(left + j * (col + gap) + col / 2, height - 7.5, title, ha='center', va='center', fontsize=9,
            fontweight='semibold')
    for i, (_, r) in enumerate(rows.iterrows()):
        top = height - 13.0 - i * row_h
        lab = f"{int(r.example)}  {LABELS[r.category]}" + (' *' if not r.near_zero else '')
        txt(left, top, lab, ha='left', va='top', fontsize=8, fontweight='medium')
        bottom = top - 4.3 - ih
        for j, (colname, m) in enumerate(zip(COL_PATHS, (None, 'PST', 'CST'))):
            x = left + j * (col + gap)
            roi = open_roi(original_path(data, r[colname]))
            # Exactly one proportional fit, with the border on the REAL ROI,
            # not on the padded panel. White background is the figure itself.
            im_aspect = roi.width / roi.height
            iw = min(col, ih * im_aspect);
            real_h = iw / im_aspect
            ax = fig.add_axes(
                [(x + (col - iw) / 2) / width, (bottom + (ih - real_h) / 2) / height, iw / width, real_h / height])
            ax.imshow(roi, interpolation='none', aspect='equal');
            ax.set_axis_off()
            ok = None if m is None else bool(r[f'image_rank1_correct_{m}'])
            color = NEUTRAL if m is None else GOOD if ok else BAD
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor=color, linewidth=0.9,
                                   clip_on=False))
            center = x + col / 2
            if m is None:
                txt(center, bottom - 1.3, f'True ID {r.identity}', ha='center', va='top', fontsize=8)
            else:
                txt(center, bottom - 1.3, f"ID {r[f'top1_identity_{m}']}  |  {'Correct' if ok else 'Incorrect'}",
                    ha='center', va='top', fontsize=8, color=color)
                margin_label = 'M (3-seed mean)' if basis == 'seed_mean' else 'M (seed 42)'
                # Display a single fish-level margin; full individual-image m
                # and fixed-seed M are retained in the CSV for traceability.
                txt(center, bottom - 5.0, f"{margin_label} = {r[f'display_margin_{m}']:+.4f}", ha='center', va='top',
                    fontsize=7.4)
    if total > 1:
        txt(width - left, 1.0, f'{page}/{total}', ha='right', va='bottom', fontsize=6, color=NEUTRAL)
    return fig


def run(args, synthetic=False):
    source, data, base = discover(args)
    df, manifest, basis, avg, review = load_candidates(source, args, synthetic=synthetic)
    geo = manifest.get('frame_geometry', {})
    aspect = float(args.aspect or geo.get('mean_original_aspect') or geo.get('canvas_aspect') or 2.6)
    require(math.isfinite(aspect) and 1.0 <= aspect <= 6.0,
            'Panel W/H must be in [1,6]; use --aspect explicitly for unusual ratios.')
    # Keep physical row height constant across pages. Avoid shrinking panels
    # to fit: reduce the page row count explicitly if the ratio is very low.
    col = (183 - 2 * 2.8 - 2 * 3.2) / 3
    max_rows = max(1, min(4, int((210 - 16) / (col / aspect + 15))))
    if args.cases_per_page > max_rows:
        print(f'[LAYOUT] cases-per-page reduced to {max_rows} to preserve panel dimensions.')
        args.cases_per_page = max_rows
    df = quality_audit(df, data, aspect, args)
    chosen, counts = select(df, args)
    out = base / (('PROVISIONAL_' if review else '') + f'n{args.num_outputs:02d}_' + datetime.now().strftime(
        '%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    df.to_csv(out / 'candidate_quality_audit.csv', index=False)
    counts.to_csv(out / 'category_counts.csv', index=False)
    chosen.to_csv(out / 'selected_examples.csv', index=False)
    source_hash = sha(source)
    info = dict(status='REVIEW_REQUIRED' if review else 'EXPORTED', synthetic=synthetic, source=str(source),
                source_sha256=source_hash, upstream_manifest_sha256=sha(source.parent / 'failure_case_manifest.json'),
                source_candidate_table_note='Full V9 candidate CSV was not hashed by V9; original primary index hash and its agreement with candidate rows were checked. No independent checkpoint rerun.',
                margin_basis=basis, margin_csv=str(avg) if avg else None, margin_csv_sha256=sha(avg) if avg else None,
                seed=42, gap_days=93, requested_examples=args.num_outputs, selected_examples=len(chosen),
                selected_near_zero=int(chosen.near_zero.sum()), near_zero_threshold=args.near_zero,
                strict_near_zero=args.strict_near_zero, cases_per_page=args.cases_per_page, aspect=aspect,
                min_panel_fill=args.min_fill, max_extreme_pixel_fraction=args.max_extreme,
                min_short_side=args.min_short_side,
                selection='Distinct fish; matched image-level error category; closest absolute normalized-centroid margin of a wrong method, then absolute frame margin for the same method and stable identifiers. Quality-screened for display only.',
                review_required=review)
    if chosen.empty:
        info['status'] = 'NO_ELIGIBLE_EXAMPLES';
        write_json(out / 'manifest.json', info)
        print(
            f'[NO FIGURE] No eligible examples. Inspect quality audit in {out}. Adjust display thresholds explicitly if justified.');
        return out
    total = math.ceil(len(chosen) / args.cases_per_page)
    pdf = out / 'Fig_compact_retrieval_examples_93d.pdf'
    with PdfPages(pdf) as book:
        for page, i in enumerate(range(0, len(chosen), args.cases_per_page), 1):
            fig = make_page(chosen.iloc[i:i + args.cases_per_page], data, aspect, basis, review, synthetic, page, total,
                            args)
            book.savefig(fig, dpi=600, facecolor='white')
            fig.savefig(out / f'Fig_compact_retrieval_examples_93d_p{page:02d}.png', dpi=600, facecolor='white')
            plt.close(fig)
    margin = (
        'the three-seed mean of the normalized five-query/normalized gallery-centroid identity separation margin' if basis == 'seed_mean' else 'the normalized five-query/normalized gallery-centroid identity separation margin for seed 42')
    caption = (
                r'\caption{Illustrative matched image-level retrieval examples at the longest post-update interval (93 days; $S_2\rightarrow S_5$). Each row shows the identical held-out query and the actual top-ranked reference image under PST and replay-restricted CST (seed 42). Correct and incorrect matches are indicated by text and blue and vermilion outlines, respectively. $M$ denotes ' + margin + r'. It is a fish-level measure, not the individual-frame retrieval margin. Examples were selected by error category, prioritizing the smallest absolute $M$ under an erroneous method, followed by the absolute image-level margin of that method, with distinct fish and a display-only ROI quality screen. Near zero was defined as $|M|\leq ' + f'{args.near_zero:g}' + r'$. An asterisk marks a closest eligible example outside this threshold. Images retain their original aspect ratios and content. These examples illustrate retrieval outcomes and do not estimate error-category prevalence.}' + '\n')
    (out / 'caption.tex').write_text(caption, encoding='utf-8')
    info['pages'] = total;
    info['selected_categories'] = counts.to_dict('records');
    info['files'] = {p.name: sha(p) for p in out.iterdir() if p.is_file()}
    write_json(out / 'manifest.json', info)
    print(counts.to_string(index=False));
    print(
        f'[DONE] {len(chosen)}/{args.num_outputs} distinct fish, {int(chosen.near_zero.sum())} near-zero, {total} page(s).\n{out}')
    if len(chosen) < args.num_outputs: print(
        '[WARNING] Requested number not available under current filters; no duplicates or replacement gallery images were introduced.')
    if review: print(
        '[WARNING] Source is PROVISIONAL. Do not submit this figure until the upstream reproduction audit is resolved.')
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project-root', default=str(PROJECT_ROOT));
    ap.add_argument('--v9-dir');
    ap.add_argument('--data-root');
    ap.add_argument('--candidates', help='Explicit V9 failure_case_candidates_93d.csv path if needed');
    ap.add_argument('--output-dir')
    ap.add_argument('--num-outputs', '--num-cases', type=int, default=NUM_OUTPUTS, help='Total distinct fish examples')
    ap.add_argument('--cases-per-page', type=int, default=CASES_PER_PAGE, choices=range(1, 5));
    ap.add_argument('--near-zero', type=float, default=NEAR_ZERO);
    ap.add_argument('--strict-near-zero', action='store_true', help='Do not select outside the near-zero threshold')
    ap.add_argument('--min-fill', type=float, default=MIN_FILL,
                    help='Minimum occupied panel fraction, for all 3 original ROIs');
    ap.add_argument('--max-extreme', type=float, default=MAX_EXTREME,
                    help='Maximum nearly black plus white pixel fraction, for each ROI');
    ap.add_argument('--min-short-side', type=int, default=40);
    ap.add_argument('--aspect', type=float, help='Common panel W/H; defaults to V9 full-dataset mean')
    ap.add_argument('--margin-basis', choices=('auto', 'mean', 'seed'), default='auto',
                    help='Use 3-seed normalized-centroid means if present; otherwise fixed seed 42');
    ap.add_argument('--margin-csv');
    ap.add_argument('--self-test', action='store_true')
    args = ap.parse_args(argv)
    require(args.num_outputs >= 1 and args.min_short_side >= 1, 'Counts must be positive.')
    require(
        0 < args.min_fill <= 1 and 0 <= args.max_extreme <= 1 and math.isfinite(args.near_zero) and args.near_zero >= 0,
        'Invalid thresholds.')
    return args


def self_test():
    # Artificial images and rows are used ONLY for an isolated layout test.
    import tempfile
    from PIL import ImageDraw
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp);
        data = root / 'data';
        data.mkdir();
        source = root / 'publication_figures' / 'failure_cases';
        source.mkdir(parents=True)
        rng = np.random.default_rng(42);
        rows = [];
        fish = []
        for i in range(9):
            ident = str(100000 + i);
            cat = i % 3;
            ok = ((0, 1), (0, 0), (1, 0))[cat]
            row = dict(source_session='S04', query_session='S07', seed=42, fold=1, identity=ident,
                       query_path=f'q{i}.png')
            f = dict(source_session='S04', query_session='S07', fold=1, identity=ident, n_seeds=3,
                     margin_definition='normalized_centroid_cosine_margin')
            for k, m in enumerate(METHODS):
                row.update({f'top1_identity_{m}': ident if ok[k] else str(900000 + i * 2 + k),
                            f'top1_gallery_path_{m}': f'{m}{i}.png', f'image_rank1_correct_{m}': ok[k],
                            f'image_margin_{m}': (.009 + i * .001) * (1 if ok[k] else -1),
                            f'centroid_margin_{m}': (.008 + i * .002) * (1 if ok[k] else -1)})
                f[m] = row[f'centroid_margin_{m}']
            fish.append(f);
            rows.append(row)
            for j, path in enumerate([row[c] for c in COL_PATHS]):
                w, h = (240, 90) if i != 0 else (120, 120)
                arr = np.uint8(np.clip(rng.normal(125, 17, (h, w, 3)), 30, 220));
                im = Image.fromarray(arr);
                draw = ImageDraw.Draw(im);
                draw.text((8, 5), 'SYNTHETIC', fill='white');
                if i == 1 and j == 2: draw.rectangle((0, 0, w // 2, h), fill='black')
                im.save(data / path)
        df = pd.DataFrame(rows);
        df.to_csv(source / 'failure_case_candidates_93d.csv', index=False);
        df.iloc[2:5].to_csv(source / 'FigS_failure_cases_index.csv', index=False)
        pd.DataFrame(fish).to_csv(source.parent / 'centroid_margins_seed_averaged.csv', index=False)
        write_json(source / 'failure_case_manifest.json',
                   dict(status='EXPORTED', review_required=False, synthetic=True, display_seed=42, gap_days=93,
                        source_session='S04', query_session='S07', frame_geometry={'mean_original_aspect': 2.65},
                        files={'FigS_failure_cases_index.csv': sha(source / 'FigS_failure_cases_index.csv')}))
        args = parse_args(
            ['--candidates', str(source / 'failure_case_candidates_93d.csv'), '--data-root', str(data), '--output-dir',
             str(root / 'out'), '--num-outputs', '3'])
        out = run(args, synthetic=True);
        s = pd.read_csv(out / 'selected_examples.csv');
        assert len(s) == 3 and s.identity.is_unique and s.category.nunique() == 3 and s.quality_ok.all();
        assert not s.identity.isin([100000, 100001]).any();
        assert read_json(out / 'manifest.json')['margin_basis'] == 'seed_mean'
        args.num_outputs = 5;
        args.cases_per_page = 2;
        out2 = run(args, synthetic=True);
        assert read_json(out2 / 'manifest.json')['pages'] == 3
        # Optionally copy one explicitly synthetic preview outside temp dir.
        import os, shutil
        dest = os.environ.get('COMPACT_FAILURE_TEST_PREVIEW')
        if dest:
            d = Path(dest);
            d.mkdir(parents=True, exist_ok=True);
            shutil.copy2(out / 'Fig_compact_retrieval_examples_93d.pdf', d / 'synthetic_layout_test.pdf')
        print(
            '[SELF-TEST PASS] Category coverage, unique fish, aspect/blank rejection, three-seed margin join, configurable total and pagination.')


if __name__ == '__main__':
    args = parse_args()
    if args.self_test:
        self_test()
    else:
        run(args)
