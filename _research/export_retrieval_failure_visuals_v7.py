#!/usr/bin/env python3
"""Standalone PST/CST failure-case PDF and individual comparison-row PNG exports.

Reads existing P08 V6+ all_identity_margins.csv and
all_image_margins_and_matches.csv; no torch, model loading, training, or GPU.
Default: fixed seed 42, up to 12 distinct fish per error category and interval.
All actual ROI images are stretched to identical 1200 x 480 pixel rectangles
(display only), with single green/red borders. Each selected PDF row is also
exported as one high-resolution three-panel PNG, grouped by interval/category.
Use --pdf-only to suppress row exports.
Audit status is retained in the console, row index and PDF metadata only;
no audit banner is drawn on any PDF page or PNG.
Margin footnotes and near-zero asterisks are omitted from case pages and PNGs;
selection flags remain in the row index.

Run from the existing project directory:
    python export_retrieval_failure_visuals_v7.py
    python export_retrieval_failure_visuals_v7.py --max-per-category 0
    python export_retrieval_failure_visuals_v7.py --days 30 63 93
    python export_retrieval_failure_visuals_v7.py --results-dir outputs/revision_P08_study8_replay_restricted_margins_v6

Requires Pillow and Matplotlib only (besides the standard library).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path

# ----------------------- EDITABLE PYCHARM SETTINGS -----------------------
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = None
DATA_ROOT = None
OUTPUT_PDF = None
SEED = 42
MAX_PER_CATEGORY = 12  # 0 = all eligible distinct fish per interval
ROWS_PER_PAGE = 4
ROI_WIDTH = 1200
ROI_HEIGHT = 480
BORDER_PX = 12
ROW_DPI = 600
EXPORT_ROWS = True
CONTEXT_FONT_SIZE = 9.0  # interval / fold / seed label (formerly 6 pt)
NEAR_ZERO = 0.02
# -----------------------------------------------------------------------
METHODS = ('PST', 'CST')
DISPLAY = dict(zip(('S03', 'S04', 'S05', 'S06', 'S07'), ('S1', 'S2', 'S3', 'S4', 'S5')))
DAYS = dict(zip(DISPLAY, (0, 29, 59, 101, 122)))
PAIRS = sorted([(s, t) for s in ('S04', 'S05', 'S06') for t in DISPLAY if DAYS[t] > DAYS[s]],
               key=lambda st: DAYS[st[1]] - DAYS[st[0]])
CATEGORIES = ('Recovered by CST (image level)', 'Incorrect under both methods', 'New CST error (image level)')
GOOD, BAD, QUERY = '#2E8B57', '#C62828', '#737373'
ID_CSV = 'all_identity_margins.csv'
FRAME_CSV = 'all_image_margins_and_matches.csv'
KEYS = ('source_session', 'query_session', 'seed', 'fold', 'identity')
ID_FIELDS = ('rank1_correct', 'predicted_identity', 'centroid_margin', 'identity_margin')
FRAME_FIELDS = ('top1_identity', 'top1_gallery_path', 'image_rank1_correct', 'image_margin', 'centroid_margin',
                'identity_margin')
HASH_FIELDS = ('gallery_path_hash', 'query_path_hash')


def need(ok, message):
    if not ok: raise ValueError(message)


def truth(x):
    s = str(x).strip().lower()
    if s in ('1', '1.0', 'true'): return True
    if s in ('0', '0.0', 'false'): return False
    raise ValueError(f'Invalid boolean value: {x!r}')


def finite(x):
    x = float(x);
    need(math.isfinite(x), 'Nonfinite archived margin');
    return x


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def read_csv(path, required=()):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        missing = set(required) - set(reader.fieldnames or [])
        need(not missing, f'{path}: missing required columns {sorted(missing)}')
        return list(reader)


def find_source(args, root):
    def complete(p):
        return (p / ID_CSV).is_file() and (p / FRAME_CSV).is_file()

    if args.results_dir:
        p = Path(args.results_dir).expanduser().resolve()
        for candidate in (p, p.parent, p.parent.parent):
            if complete(candidate): return candidate
        raise FileNotFoundError(f'Both {ID_CSV} and {FRAME_CSV} are required in the completed P08 result root: {p}')
    prefix = 'revision_P08_study8_replay_restricted_margins_v'
    candidates = []
    for p in (root / 'outputs').glob(prefix + '*'):
        v = p.name[len(prefix):]
        if v.isdigit() and int(v) >= 6 and complete(p): candidates.append((int(v), p))
    need(bool(candidates),
         'No completed V6+ P08 result found. Set --results-dir to the folder containing both full matched CSV files. No inference will be attempted.')
    return max(candidates)[1]


def archived_status(source):
    """Retain original audit warning; this is not a new inference audit."""
    reasons = []
    if (source / 'PROVISIONAL_REVIEW_REQUIRED').exists() or 'PROVISIONAL_REVIEW_REQUIRED' in source.parts:
        reasons.append('provisional result tree')
    review = source / 'DIAGNOSTIC_COMPLETE_REVIEW_REQUIRED.json'
    approved = source / 'ANALYSIS_COMPLETE.json'
    if review.is_file(): reasons.append('archived reproduction review required')
    if not approved.is_file(): reasons.append('no approved completion marker')
    for marker in (review, approved):
        if marker.is_file():
            m = read_json(marker)
            if m.get('adopted_cst') is not None:
                need(m['adopted_cst'] == 'kd06_replay_mean_decay50', f'Unexpected adopted CST: {marker}')
            if m.get('review_required_evaluations', 0): reasons.append('flagged archived evaluations')
    audit = source / 'metric_reproduction_audit.csv'
    if audit.is_file():
        rows = read_csv(audit, ('archive_review_required',))
        if len(rows) != 180: reasons.append('archive audit does not contain 180 evaluations')
        if any(truth(r['archive_review_required']) for r in rows): reasons.append(
            'archive audit has flagged evaluations')
    else:
        reasons.append('archive audit unavailable')
    return bool(reasons), list(dict.fromkeys(reasons))


def keyed(rows, fields):
    out = {}
    for r in rows:
        k = tuple(r[f] for f in fields)
        need(k not in out, f'Duplicate archived evaluation key: {k}')
        out[k] = r
    return out


def load_matched(source, seed, pairs):
    """Rejoin full per-method rows, preserving exact archived decisions and paths.

    Require the complete 311-fish, five-query fixed-seed population for each
    requested interval, not an already selected atlas subset.
    """
    ids = read_csv(source / ID_CSV,
                   ('method', *KEYS, *ID_FIELDS, *HASH_FIELDS, 'n_query_frames', 'n_gallery_identities'))
    frames = read_csv(source / FRAME_CSV, ('method', *KEYS, 'query_path', *FRAME_FIELDS, *HASH_FIELDS))
    wanted = set(pairs)

    def selected(rows, method):
        return [r for r in rows if r['method'] == method and int(r['seed']) == seed and (r['source_session'],
                                                                                         r['query_session']) in wanted]

    ids_by = {m: keyed(selected(ids, m), KEYS) for m in METHODS}
    fr_by = {m: keyed(selected(frames, m), (*KEYS, 'query_path')) for m in METHODS}
    need(ids_by['PST'].keys() == ids_by['CST'].keys(), 'PST/CST identity keys differ')
    need(fr_by['PST'].keys() == fr_by['CST'].keys(), 'PST/CST query keys differ')
    by_pair = defaultdict(list);
    fish_by_pair = defaultdict(set);
    folds_by_pair = defaultdict(dict);
    frame_counts = defaultdict(int)
    for k, p in ids_by['PST'].items():
        c = ids_by['CST'][k];
        pair = k[:2];
        identity = k[4]
        for m, r in zip(METHODS, (p, c)):
            need(int(r['n_query_frames']) == 5 and int(r['n_gallery_identities']) == 311,
                 'Unexpected query/gallery protocol')
            need(truth(r['rank1_correct']) == (r['predicted_identity'] == identity),
                 'Archived identity decision inconsistent')
            for field in ('centroid_margin', 'identity_margin'): finite(r[field])
        for field in HASH_FIELDS: need(bool(p[field]) and p[field] == c[field], f'PST/CST {field} differs: {k}')
        need(identity not in fish_by_pair[pair], f'Fish appears in multiple folds: {pair}, {identity}')
        fish_by_pair[pair].add(identity);
        folds_by_pair[pair][identity] = k[3]
    for k, p in fr_by['PST'].items():
        c = fr_by['CST'][k];
        pair = k[:2];
        ik = k[:-1];
        identity = k[4]
        need(ik in ids_by['PST'], f'Missing fish-level result: {ik}')
        for field in HASH_FIELDS: need(bool(p[field]) and p[field] == c[field], f'PST/CST {field} differs: {k}')
        row = dict(zip((*KEYS, 'query_path'), k));
        frame_counts[ik] += 1
        for m, r in zip(METHODS, (p, c)):
            ir = ids_by[m][ik]
            for field in HASH_FIELDS: need(r[field] == ir[field], f'Identity/frame {field} mismatch: {ik}')
            need(truth(r['image_rank1_correct']) == (r['top1_identity'] == identity),
                 f'Image decision inconsistent: {k}, {m}')
            for field in ('centroid_margin', 'identity_margin'):
                need(abs(finite(r[field]) - finite(ir[field])) <= 2e-8, f'Identity/frame margin mismatch: {k}, {m}')
            finite(r['image_margin'])
            row.update({f'{f}_{m}': r[f] for f in FRAME_FIELDS})
            row.update({f'{f}_{m}': ir[f] for f in ID_FIELDS})
        by_pair[pair].append(row)
    for pair in pairs:
        need(len(fish_by_pair[pair]) == 311 and len(by_pair[pair]) == 1555,
             f'Incomplete fixed-seed population for {pair}: {len(fish_by_pair[pair])} fish, {len(by_pair[pair])} frames; expected 311 and 1555')
        fold_counts = {f: sum(v == f for v in folds_by_pair[pair].values()) for f in ('1', '2', '3', '4', '5')}
        need(fold_counts == {'1': 63, '2': 62, '3': 62, '4': 62, '5': 62},
             f'Unexpected fixed fold sizes for {pair}: {fold_counts}')
    need(all(frame_counts[k] == 5 for k in ids_by['PST']), 'Every fish must have five shared query frames')
    need(all(folds_by_pair[pair] == folds_by_pair[pairs[0]] for pair in pairs),
         'Identity/fold assignment changed between intervals')
    return by_pair


def category(r):
    p = truth(r['image_rank1_correct_PST']);
    c = truth(r['image_rank1_correct_CST'])
    if not p and c: return CATEGORIES[0]
    if not p and not c: return CATEGORIES[1]
    if p and not c: return CATEGORIES[2]
    return None


def choose_cases(rows, limit, near_zero, ids_filter):
    """Deterministic near-zero-first selection, using one actual frame per fish/pair.

    Same erroneous method supplies both |M| and |m|. Reserve one fish for each
    available category (scarcer categories first), then round-robin fill.
    No image inspection, no best-seed selection, no invented failures.
    """
    candidates = {c: [] for c in CATEGORIES}
    for row in rows:
        if ids_filter and row['identity'] not in ids_filter: continue
        c = category(row)
        if c is None: continue
        r = dict(row)
        priority = min((abs(finite(r[f'centroid_margin_{m}'])), abs(finite(r[f'image_margin_{m}'])),
                        int(truth(r[f'rank1_correct_{m}'])), j)
                       for j, m in enumerate(METHODS) if not truth(r[f'image_rank1_correct_{m}']))
        r['category'] = c;
        r['near_zero'] = priority[0] <= near_zero
        r['_priority'] = (*priority, r['identity'], r['query_path'])
        candidates[c].append(r)
    for c in CATEGORIES: candidates[c].sort(key=lambda r: r['_priority'])
    available = {c: len({r['identity'] for r in candidates[c]}) for c in CATEGORIES}
    selected = {c: [] for c in CATEGORIES};
    used = set()
    order = sorted(CATEGORIES, key=lambda c: (available[c], CATEGORIES.index(c)))
    while True:
        changed = False
        for c in order:
            if limit and len(selected[c]) >= limit: continue
            row = next((r for r in candidates[c] if r['identity'] not in used), None)
            if row is not None:
                selected[c].append(row);
                used.add(row['identity']);
                changed = True
        if not changed: break
    out = [r for c in CATEGORIES for r in selected[c]]
    need(len(out) == len({r['identity'] for r in out}), 'Duplicate selected fish in interval')
    return out, available, {c: len(selected[c]) for c in CATEGORIES}


def original_path(data, rel):
    root = data.resolve();
    p = (root / rel).resolve()
    need(root in p.parents and p.is_file(), f'Missing or out-of-dataset ROI: {p}')
    return p


def panel_image(data, rel, color, args):
    from PIL import Image, ImageOps, ImageColor
    w, h, b = args.roi_width, args.roi_height, args.border_px
    with Image.open(original_path(data, rel)) as src:
        im = ImageOps.exif_transpose(src).convert('RGB')
        resized = im.resize((w - 2 * b, h - 2 * b), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (w, h), ImageColor.getrgb(color));
    canvas.paste(resized, (b, b))
    need(canvas.size == (w, h), 'Standard ROI dimension mismatch')
    return canvas


def display_pair(pair):
    s, t = pair;
    return f'{DISPLAY[s]} to {DISPLAY[t]} | {DAYS[t] - DAYS[s]} d'


def layout(args):
    width = 183.0;
    margin = 4.5;
    gap = 3.5;
    col = (width - 2 * margin - 2 * gap) / 3
    ratio = args.roi_width / args.roi_height
    # Fixed panel dimensions across every page, even a short final section.
    head, tail, text_h = 15.0, 8.0, 14.0
    img_w = min(col - .8, ((170 - head - tail) / 4 - text_h) * ratio)
    img_h = img_w / ratio;
    row_h = img_h + text_h
    return dict(width=width, height=head + args.rows_per_page * row_h + tail, margin=margin, gap=gap, col=col,
                head=head, tail=tail, img_w=img_w, img_h=img_h, row_h=row_h)


def make_figure(args):
    import matplotlib.pyplot as plt
    g = layout(args);
    w, h = g['width'], g['height']
    fig = plt.figure(figsize=(w / 25.4, h / 25.4), facecolor='white')

    def txt(x, y, s, **kw): return fig.text(x / w, y / h, s, **kw)

    return fig, txt, g


def draw_case_row(fig, txt, g, r, pair, data, args, top):
    """One shared renderer for PDF rows and independently exported PNGs."""
    w, h, left = g['width'], g['height'], g['margin'];
    right = w - left
    cat = r['category']
    txt(left, top, cat, fontsize=7.4, fontweight='medium', va='top')
    context = display_pair(pair) + f' | fold {r["fold"]} | seed {r["seed"]}'
    txt(right, top, context, ha='right', va='top', fontsize=args.context_font_size, fontweight='bold', color='#333333')
    bottom = top - 4.8 - g['img_h']
    for j, m in enumerate((None, 'PST', 'CST')):
        cx = left + j * (g['col'] + g['gap']) + g['col'] / 2
        ok = None if m is None else truth(r[f'image_rank1_correct_{m}'])
        color = QUERY if m is None else GOOD if ok else BAD
        rel = r['query_path'] if m is None else r[f'top1_gallery_path_{m}']
        ax = fig.add_axes([(cx - g['img_w'] / 2) / w, bottom / h, g['img_w'] / w, g['img_h'] / h])
        ax.imshow(panel_image(data, rel, color, args), aspect='auto', interpolation='none');
        ax.set_axis_off()
        if m is None:
            txt(cx, bottom - 1.0, f'True ID {r["identity"]}', ha='center', va='top', fontsize=7)
            fused = ' / '.join('correct' if truth(r[f'rank1_correct_{a}']) else 'incorrect' for a in METHODS)
            txt(cx, bottom - 4.2, 'Five-frame PST/CST: ' + fused, ha='center', va='top', fontsize=6.3, color='#555555')
        else:
            txt(cx, bottom - 1.0, f'ID {r[f"top1_identity_{m}"]} | ' + ('Correct' if ok else 'Incorrect'), ha='center',
                va='top', fontsize=7, color=color)
            txt(cx, bottom - 4.2,
                f'm = {float(r[f"image_margin_{m}"]):+.4f}; M = {float(r[f"centroid_margin_{m}"]):+.4f}', ha='center',
                va='top', fontsize=6.6)


def render_row(r, pair, data, args, review):
    """Same three panels, text and physical proportions as a row in the PDF."""
    import matplotlib.pyplot as plt
    g = layout(args).copy();
    w = g['width'];
    h = g['row_h'] + 3.0;
    g['height'] = h
    fig = plt.figure(figsize=(w / 25.4, h / 25.4), facecolor='white')

    def txt(x, y, s, **kw): return fig.text(x / w, y / h, s, **kw)

    draw_case_row(fig, txt, g, r, pair, data, args, h - 2.0)
    return fig


CATEGORY_DIRS = dict(zip(CATEGORIES, ('01_Recovered_by_CST', '02_Incorrect_under_both', '03_New_CST_error')))


def interval_dir(pair):
    s, t = pair
    return f'{DAYS[t] - DAYS[s]:03d}d_{DISPLAY[s]}_to_{DISPLAY[t]}'


def safe_token(value):
    return re.sub(r'[^A-Za-z0-9._-]+', '-', str(value)).strip('.-') or 'unknown'


def export_row(r, pair, data, args, review, page, row_on_page, folder):
    """Save the entire row, not three separate images; return its exact provenance."""
    import matplotlib.pyplot as plt
    target = folder / interval_dir(pair) / CATEGORY_DIRS[r['category']]
    target.mkdir(parents=True, exist_ok=True)
    qtoken = hashlib.sha256(r['query_path'].encode('utf-8')).hexdigest()[:10]
    name = (f'true-{safe_token(r["identity"])}__PST-{safe_token(r["top1_identity_PST"])}'
            f'__CST-{safe_token(r["top1_identity_CST"])}__fold-{int(r["fold"]):02d}'
            f'__seed-{int(r["seed"])}__q-{qtoken}.png')
    path = target / name;
    need(not path.exists(), f'Duplicate row output: {path}')
    fig = render_row(r, pair, data, args, review)
    try:
        # Never crop tight: retain fixed row dimensions and exact alignment.
        fig.savefig(path, dpi=args.row_dpi, facecolor='white')
    finally:
        plt.close(fig)
    from PIL import Image
    with Image.open(path) as im:
        width, height = im.size
    s, t = pair
    return dict(png_path=path.relative_to(folder).as_posix(), pdf_page=page, row_on_page=row_on_page,
                reference_session=DISPLAY[s], test_session=DISPLAY[t], gap_days=DAYS[t] - DAYS[s],
                category=r['category'], true_id=r['identity'], pst_top1_id=r['top1_identity_PST'],
                cst_top1_id=r['top1_identity_CST'], fold=r['fold'], seed=r['seed'], near_zero=r['near_zero'],
                pst_image_correct=truth(r['image_rank1_correct_PST']),
                cst_image_correct=truth(r['image_rank1_correct_CST']),
                pst_five_frame_correct=truth(r['rank1_correct_PST']),
                cst_five_frame_correct=truth(r['rank1_correct_CST']),
                pst_image_margin=r['image_margin_PST'], cst_image_margin=r['image_margin_CST'],
                pst_centroid_margin=r['centroid_margin_PST'], cst_centroid_margin=r['centroid_margin_CST'],
                query_path=r['query_path'], pst_gallery_path=r['top1_gallery_path_PST'],
                cst_gallery_path=r['top1_gallery_path_CST'],
                width_px=width, height_px=height, dpi=args.row_dpi, provisional=review)


ROW_INDEX_FIELDS = ('png_path', 'pdf_page', 'row_on_page', 'reference_session', 'test_session', 'gap_days', 'category',
                    'true_id',
                    'pst_top1_id', 'cst_top1_id', 'fold', 'seed', 'near_zero', 'pst_image_correct', 'cst_image_correct',
                    'pst_five_frame_correct', 'cst_five_frame_correct', 'pst_image_margin', 'cst_image_margin',
                    'pst_centroid_margin', 'cst_centroid_margin', 'query_path', 'pst_gallery_path', 'cst_gallery_path',
                    'width_px', 'height_px', 'dpi', 'provisional')


def write_row_index(folder, records):
    with (folder / 'row_index.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=ROW_INDEX_FIELDS);
        writer.writeheader();
        writer.writerows(records)
    need(len({r['png_path'] for r in records}) == len(records), 'Duplicate row index paths')
    need(len({(r['width_px'], r['height_px']) for r in records}) <= 1, 'Inconsistent exported row dimensions')


def render_page(rows, pair, data, args, review, page, local, total):
    fig, txt, g = make_figure(args);
    w, h, left = g['width'], g['height'], g['margin'];
    right = w - left
    txt(left, h - 2, display_pair(pair) + f'  |  Page {local}/{total}', fontsize=9, fontweight='bold', va='top')
    for j, title in enumerate(('Query', 'PST top-1', 'CST top-1')):
        txt(left + j * (g['col'] + g['gap']) + g['col'] / 2, h - 10, title, ha='center', va='center', fontsize=8.5,
            fontweight='bold')
    if not rows:
        txt(left, h - 22, 'No eligible image-level errors at the selected seed and filters.', fontsize=9, va='top')
        txt(left, h - 29, 'No example has been fabricated or substituted.', fontsize=8, va='top', color='#555555')
    for i, r in enumerate(rows):
        draw_case_row(fig, txt, g, r, pair, data, args, h - g['head'] - i * g['row_h'])
    txt(right, 2.1, f'{page}', fontsize=6.4, ha='right', va='center', color='#555555')
    return fig


def summary_page(sections, args, review):
    fig, txt, g = make_figure(args);
    w, h, left = g['width'], g['height'], g['margin']
    # Use a full-height overview even when the case layout has only one row.
    import matplotlib.pyplot as plt
    plt.close(fig)
    h = 160.0;
    fig = plt.figure(figsize=(w / 25.4, h / 25.4), facecolor='white')

    def txt(x, y, s, **kw):
        return fig.text(x / w, y / h, s, **kw)

    txt(left, h - 8, 'Matched PST/CST retrieval examples', fontsize=15, fontweight='bold', va='top')
    txt(left, h - 19,
        f'{len(sections)} forward intervals | Fixed seed {args.seed} | One query per selected fish and interval',
        fontsize=9, va='top')
    headers = ('Reference to test', 'Days', 'Recovered', 'Both wrong', 'New CST error', 'Start page')
    xs = (left, 65, 91, 116, 143, 175);
    y = h - 41
    for j, (x, label) in enumerate(zip(xs, headers)): txt(x, y, label, fontsize=7.7, fontweight='bold',
                                                          ha='left' if j == 0 else 'right', va='center')
    from matplotlib.lines import Line2D
    fig.add_artist(
        Line2D([left / w, (w - left) / w], [(y - 4) / h] * 2, transform=fig.transFigure, color='#b5b5b5', linewidth=.7))
    for i, sec in enumerate(sections):
        s, t = sec['pair'];
        y = h - 52 - i * 9
        vals = [f'{DISPLAY[s]} to {DISPLAY[t]}', str(DAYS[t] - DAYS[s]), *[str(sec['counts'][c]) for c in CATEGORIES],
                str(sec['start'])]
        for j, (x, value) in enumerate(zip(xs, vals)): txt(x, y, value, fontsize=8.5, ha='left' if j == 0 else 'right',
                                                           va='center')
    y = h - 52 - len(sections) * 9 - 6
    lines = [(
                 'All eligible distinct fish, one selected frame per fish.' if args.max_per_category == 0 else f'Up to {args.max_per_category} distinct fish per error category per interval; categories can be smaller.'),
             'Selection uses the actual image-level decisions, then smallest absolute centroid and image margins.',
             f'Near-zero convention: |M| <= {args.near_zero:g}; cases outside this threshold may also be selected.',
             'Green = correct; red = incorrect; gray = query. Five-frame decisions are shown separately.',
             f'ROIs are resized directly to {args.roi_width} x {args.roi_height} px; aspect ratios change for display only.',
             'No model, dataset or metric was modified. These examples are illustrative, not error rates.',
             'S1 to S2 is excluded: it is the common initialization stage, not a matched PST/CST adaptation pair.']
    for line in lines: txt(left, y, line, fontsize=7, va='top', color='#333333');y -= 5.3
    return fig


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--project-root', default=str(PROJECT_ROOT));
    p.add_argument('--results-dir', default=RESULTS_DIR)
    p.add_argument('--data-root', default=DATA_ROOT);
    p.add_argument('--output-pdf', default=OUTPUT_PDF)
    p.add_argument('--seed', type=int, choices=(42, 123, 2026), default=SEED)
    p.add_argument('--max-per-category', '--failure-cases-per-category', dest='max_per_category', type=int,
                   default=MAX_PER_CATEGORY, help='Per interval; 0 includes all eligible distinct fish')
    p.add_argument('--days', type=int, nargs='+', choices=tuple(DAYS[t] - DAYS[s] for s, t in PAIRS),
                   help='Default all six matched intervals')
    p.add_argument('--ids', nargs='+', help='Optional exact true fish IDs')
    p.add_argument('--rows-per-page', type=int, choices=(1, 2, 3, 4), default=ROWS_PER_PAGE)
    p.add_argument('--roi-width', type=int, default=ROI_WIDTH);
    p.add_argument('--roi-height', type=int, default=ROI_HEIGHT)
    p.add_argument('--border-px', type=int, default=BORDER_PX)
    p.add_argument('--context-font-size', type=float, default=CONTEXT_FONT_SIZE,
                   help='Session/day/fold/seed line; default 9 pt')
    p.add_argument('--near-zero', type=float, default=NEAR_ZERO)
    p.add_argument('--row-dpi', type=int, default=ROW_DPI,
                   help='DPI of separately exported complete-row PNGs; default 600')
    p.add_argument('--pdf-only', action='store_true', default=not EXPORT_ROWS,
                   help='Skip separate row PNGs and their CSV index')
    return p.parse_args()


def main():
    args = parse_args()
    need(150 <= args.row_dpi <= 1200, 'Row DPI must be between 150 and 1200')
    need(args.max_per_category >= 0 and 0 <= args.near_zero <= 2, 'Invalid case limit or near-zero threshold')
    need(6 <= args.context_font_size <= 10, 'Context font must be between 6 and 10 pt to fit the fixed page')
    need(1 <= args.border_px and min(args.roi_width, args.roi_height) > 2 * args.border_px + 4 and max(args.roi_width,
                                                                                                       args.roi_height) <= 10000,
         'Invalid ROI dimensions')
    need(1.5 <= args.roi_width / args.roi_height <= 4,
         'Use a horizontal ROI aspect ratio between 1.5 and 4 for this layout')
    root = Path(args.project_root).expanduser().resolve();
    data = Path(args.data_root or root / 'data').expanduser().resolve()
    need(data.is_dir(), f'Data root not found: {data}');
    source = find_source(args, root)
    review, reasons = archived_status(source)
    pairs = [p for p in PAIRS if not args.days or DAYS[p[1]] - DAYS[p[0]] in args.days]
    print(
        f'[SOURCE] {source}\n[DATA] {data}\n[SEED] {args.seed}\n[EXPORT] {len(pairs)} intervals; no GPU or inference; row PNGs: {not args.pdf_only}',
        flush=True)
    if review: print('[PROVISIONAL] ' + '; '.join(reasons), flush=True)
    matched = load_matched(source, args.seed, pairs)
    sections = [];
    page = 2
    for pair in pairs:
        rows, available, counts = choose_cases(matched[pair], args.max_per_category, args.near_zero,
                                               set(args.ids or []))
        pages = max(1, math.ceil(len(rows) / args.rows_per_page))
        for r in rows:
            for field in ('query_path', 'top1_gallery_path_PST', 'top1_gallery_path_CST'): original_path(data, r[field])
        sections.append(dict(pair=pair, rows=rows, counts=counts, available=available, start=page, pages=pages));
        page += pages
        print(
            f'[CASES] {display_pair(pair)}: {len(rows)} selected | {counts} | available distinct fish by category: {available}',
            flush=True)
    out = Path(
        args.output_pdf or root / 'outputs/revision_failure_visualization_all_intervals_v7/Reviewer_failure_cases_all_intervals.pdf').expanduser().resolve()
    need(out.suffix.lower() == '.pdf', 'Output must be a PDF filename')
    need(all(p not in out.parents for p in (data, source)), 'Choose an output outside original data and result trees')

    def row_dir(pdf):
        return pdf.with_name(pdf.stem + '_rows')

    if args.output_pdf is None:
        base = out;
        n = 2
        while out.exists() or (not args.pdf_only and row_dir(out).exists()):
            out = base.with_name(f'{base.stem}_{n:02d}.pdf');
            n += 1
    need(not out.exists(), f'Output already exists: {out}')
    rows_out = row_dir(out);
    rows_tmp = rows_out.with_name(rows_out.name + '.tmp')
    if not args.pdf_only:
        need(not rows_out.exists() and not rows_tmp.exists(), f'Row output already exists: {rows_out} or {rows_tmp}')
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.pdf');
    need(not tmp.exists(), f'Temporary file already exists: {tmp}')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7})
    records = []
    try:
        if not args.pdf_only:
            rows_tmp.mkdir()
            for sec in sections: (rows_tmp / interval_dir(sec['pair'])).mkdir()
        with PdfPages(tmp, metadata={'Title': 'Matched PST/CST failure cases - all requested intervals',
                                     'Subject': 'Visualization only; archived fixed-seed results; ' + (
                                     'provisional' if review else 'source completion status retained')}) as pdf:
            fig = summary_page(sections, args, review);
            pdf.savefig(fig, dpi=600, facecolor='white');
            plt.close(fig)
            for sec in sections:
                for j in range(sec['pages']):
                    rows = sec['rows'][j * args.rows_per_page:(j + 1) * args.rows_per_page]
                    fig = render_page(rows, sec['pair'], data, args, review, sec['start'] + j, j + 1, sec['pages'])
                    pdf.savefig(fig, dpi=600, facecolor='white');
                    plt.close(fig)
                    if not args.pdf_only:
                        for k, r in enumerate(rows, 1):
                            records.append(
                                export_row(r, sec['pair'], data, args, review, sec['start'] + j, k, rows_tmp))
                print(f'[SECTION DONE] {display_pair(sec["pair"])} | {len(sec["rows"])} rows', flush=True)
        if not args.pdf_only:
            need(len(records) == sum(len(sec['rows']) for sec in sections), 'PNG/PDF row count mismatch')
            write_row_index(rows_tmp, records)
            rows_tmp.rename(rows_out)
        tmp.replace(out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        if not args.pdf_only and rows_tmp.exists(): shutil.rmtree(rows_tmp)
        raise
    print(f'[DONE] {sum(len(s["rows"]) for s in sections)} cases, {page - 1} pages\n{out}', flush=True)
    if not args.pdf_only: print(
        f'[ROW EXPORT] {len(records)} individual comparison PNGs\n{rows_out}\nIndex: {rows_out / "row_index.csv"}',
        flush=True)


if __name__ == '__main__': main()
