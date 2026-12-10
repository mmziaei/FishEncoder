#!/usr/bin/env python3
"""COMPAG revision R4-Q4.1: PST and adopted CST mAP@5 versus elapsed days.

Standalone, CPU-only publication figure. No training, no checkpoint loading,
no estimation of unreported test results. The embedded values are the reported
pair-level means and sample SDs in the 2026-12-05 revised manuscript Tables 2
and 3 (three seeds averaged within each of five folds). The adopted CST is
replay-restricted distillation, kd06_replay_mean_decay50, not the historical
ablation or another candidate.

Run from PyCharm or the project root:
    python run_R4_Q4_1_temporal_performance_v3.py
Optional verification against the current LaTeX main manuscript:
    python run_R4_Q4_1_temporal_performance_v3.py --verify-tex main.tex
Optional output directory:
    python run_R4_Q4_1_temporal_performance_v3.py --out-dir outputs/temporal_figure

Requirements: matplotlib (and its NumPy/Pillow dependencies).
All files are newly generated; no experiment files are modified.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

# ======================= PYCHARM SETTINGS =======================
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'revision_R4_Q4_1_temporal_performance_v3'
# Set this to the current main.tex path if desired. None = embedded table values.
VERIFY_TEX = None
FIGURE_WIDTH_MM = 140
FIGURE_HEIGHT_MM = 88
PST_COLOR = '#0072B2'
CST_COLOR = '#D55E00'
PNG_DPI = 600
TIFF_DPI = 1000
# ===================== END PYCHARM SETTINGS =====================

SOURCE_VERSION = 'Main manuscript snapshot, 2026-12-05 (Tables 2 and 3)'
ADOPTED_CST = 'kd06_replay_mean_decay50'
SEEDS = (42, 123, 2026)
FOLD_TEST_FISH = (63, 62, 62, 62, 62)
SESSION_DAYS = {1: 0, 2: 29, 3: 59, 4: 101, 5: 122}
SESSION_RAW = {i: f'S{i+2:02d}' for i in SESSION_DAYS}

@dataclass(frozen=True)
class Result:
    source: int
    target: int
    days: int
    pst_mean: float
    pst_sd: float
    cst_mean: float | None = None
    cst_sd: float | None = None

    @property
    def matched(self) -> bool:
        return self.cst_mean is not None

    @property
    def pair(self) -> str:
        return f'S{self.source}->S{self.target}'

# Exact two-decimal values from the reported manuscript tables. Missing CST is
# structurally unavailable (S1 is the initial PST teacher); not zero and not NaN
# interpolated to an untested 122-day adaptation interval.
RESULTS = (
    Result(4, 5, 21, 99.18, 0.39, 99.59, 0.54),
    Result(1, 2, 29, 94.59, 0.86),
    Result(2, 3, 30, 97.20, 1.27, 98.58, 0.80),
    Result(3, 4, 42, 95.71, 1.06, 97.97, 0.62),
    Result(1, 3, 59, 91.75, 1.29),
    Result(3, 5, 63, 87.43, 2.07, 93.10, 1.03),
    Result(2, 4, 72, 79.46, 4.27, 87.06, 3.10),
    Result(2, 5, 93, 65.00, 6.03, 74.74, 3.89),
    Result(1, 4, 101, 56.64, 2.70),
    Result(1, 5, 122, 42.72, 2.77),
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_results(rows):
    expected_pst = {(i, j) for i in range(1, 5) for j in range(i+1, 6)}
    expected_cst = {(i, j) for i in range(2, 5) for j in range(i+1, 6)}
    require(len(rows) == 10, 'Expected exactly ten PST forward pairs.')
    require({(r.source, r.target) for r in rows} == expected_pst,
            'Unexpected or duplicate PST pairs.')
    require({(r.source, r.target) for r in rows if r.matched} == expected_cst,
            'CST must comprise the six pairs after a genuine adaptation.')
    for r in rows:
        require(r.days == SESSION_DAYS[r.target] - SESSION_DAYS[r.source],
                f'Incorrect elapsed days: {r.pair}.')
        require((r.cst_mean is None) == (r.cst_sd is None),
                f'Partial CST row: {r.pair}.')
        for mean, sd in [(r.pst_mean, r.pst_sd), (r.cst_mean, r.cst_sd)]:
            if mean is None:
                continue
            require(np.isfinite(mean) and 0 <= mean <= 100,
                    f'Invalid mean for {r.pair}.')
            require(np.isfinite(sd) and 0 <= sd <= 100,
                    f'Invalid SD for {r.pair}.')
    require(sum(FOLD_TEST_FISH) == 311, 'Invalid fold count.')


def extract_table(text, label):
    """Find one tabular body associated with a unique manuscript table label."""
    token = r'\label{' + label + '}'
    require(text.count(token) == 1, f'Expected unique label {token}.')
    after = text.split(token, 1)[1]
    match = re.search(r'\\begin\{tabularx\}([\s\S]*?)\\end\{tabularx\}', after)
    require(match is not None, f'No tabularx found after {token}.')
    result = {}
    for row in match.group(1).split(r'\\'):
        m = re.search(r'S_?\{?([1-5])\}?\s*\$?\s*\\rightarrow\s*\$?\s*S_?\{?([1-5])\}?\s*\$?\s*&\s*(\d+)\s*&', row)
        if m is None:
            continue
        i, j, days = map(int, m.groups())
        metrics = re.findall(r'([0-9]+(?:\.[0-9]+)?)\s*\\pm\s*([0-9]+(?:\.[0-9]+)?)', row[m.end():])
        require(len(metrics) == 3, f'Expected three metric columns for S{i}->S{j}.')
        require((i,j) not in result, 'Duplicate pair in manuscript table.')
        mean, sd = map(float, metrics[1])  # Image Rank-1, mAP@5, score-fused Rank-1
        result[i,j] = (days, mean, sd)
    return result


def verify_tex(path, rows):
    """Fail closed if any number or pair differs from the frozen source snapshot.

    This is not a general LaTeX parser. It validates the known table format;
    if the table layout is changed, update the explicit source rows and parser.
    """
    source = path.read_text(encoding='utf-8-sig')
    # Strip ordinary LaTeX comments, leaving escaped percent signs intact.
    source = re.sub(r'(?<!\\)%[^\n]*', '', source)
    pst = extract_table(source, 'tab:cross_session_full_gallery')
    cst = extract_table(source, 'tab:cst_forward')
    want_pst = {(r.source,r.target):(r.days,r.pst_mean,r.pst_sd) for r in rows}
    want_cst = {(r.source,r.target):(r.days,r.cst_mean,r.cst_sd) for r in rows if r.matched}
    for name, actual, expected in [('PST',pst,want_pst), ('CST',cst,want_cst)]:
        require(set(actual)==set(expected), f'{name} manuscript pairs differ: {actual.keys()}')
        for key in expected:
            require(actual[key]==expected[key],
                    f'{name} S{key[0]}->S{key[1]} mismatch: manuscript {actual[key]} vs frozen {expected[key]}. Update values only after checking the adopted result source.')
    print(f'[VERIFY] All 16 pair-level mean/SD entries agree with {path.name}.')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 9, 'axes.labelsize': 10,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'legend.fontsize': 9, 'mathtext.fontset': 'stixsans',
        'axes.linewidth': 0.8, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#202020',
        'axes.labelcolor': '#202020', 'xtick.color': '#202020',
        'ytick.color': '#202020', 'xtick.direction': 'out',
        'ytick.direction': 'out', 'xtick.major.size': 3.5,
        'ytick.major.size': 3.5, 'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'svg.fonttype': 'none', 'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
    })


def plot_results(rows, out):
    """All observed pairs on one axis. No offset, fit, or interpolation.

    Hollow PST circles and smaller solid CST diamonds allow the two short-gap
    points to remain distinguishable at their true elapsed days. Means and
    sample SDs are unchanged, including SD bars extending above 100%.
    """
    set_style()
    fig, ax = plt.subplots(figsize=(FIGURE_WIDTH_MM / 25.4, FIGURE_HEIGHT_MM / 25.4))
    fig.subplots_adjust(left=.125, right=.98, bottom=.17, top=.94)
    ax.set_xlim(15, 128)
    ax.set_ylim(36, 104)
    ax.set_xticks(np.arange(20, 121, 20))
    ax.set_yticks(np.arange(40, 101, 10))
    ax.set_axisbelow(True)
    ax.grid(False)
    ax.set_xlabel('Elapsed time (days)', labelpad=7)
    ax.set_ylabel('mAP@5 (%)', labelpad=8)
    ax.tick_params(pad=4)

    # Draw uncertainty first, then means, so neither marker is hidden by a bar.
    matched = [r for r in rows if r.matched]
    for subset, mean_field, sd_field, color, caps in (
        (rows, 'pst_mean', 'pst_sd', PST_COLOR, 3.0),
        (matched, 'cst_mean', 'cst_sd', CST_COLOR, 1.8),
    ):
        ax.errorbar([r.days for r in subset],
                    [getattr(r, mean_field) for r in subset],
                    yerr=[getattr(r, sd_field) for r in subset],
                    fmt='none', ecolor=color, elinewidth=1.0,
                    capsize=caps, capthick=0.85, zorder=2)
    ax.plot([r.days for r in rows], [r.pst_mean for r in rows],
            linestyle='none', marker='o', markersize=6.7,
            markerfacecolor='white', markeredgecolor=PST_COLOR,
            markeredgewidth=1.35, zorder=3)
    ax.plot([r.days for r in matched], [r.cst_mean for r in matched],
            linestyle='none', marker='D', markersize=4.7,
            markerfacecolor=CST_COLOR, markeredgecolor=CST_COLOR,
            markeredgewidth=.65, zorder=4)

    handles = [
        Line2D([], [], linestyle='none', marker='o', markersize=6.7,
               markerfacecolor='white', markeredgecolor=PST_COLOR,
               markeredgewidth=1.35, label='PST'),
        Line2D([], [], linestyle='none', marker='D', markersize=4.7,
               markerfacecolor=CST_COLOR, markeredgecolor=CST_COLOR,
               markeredgewidth=.65, label='CST'),
    ]
    ax.legend(handles=handles, loc='upper right', ncol=2, frameon=False,
              handletextpad=.45, handlelength=1.25, columnspacing=1.35,
              borderaxespad=.55)
    base = out / 'Fig_temporal_performance_PST_CST_v3'
    for ext in ('pdf', 'svg'):
        fig.savefig(base.with_suffix('.' + ext))
    fig.savefig(base.with_suffix('.png'), dpi=PNG_DPI)
    fig.savefig(base.with_suffix('.tiff'), dpi=TIFF_DPI,
                pil_kwargs={'compression': 'tiff_lzw'})
    plt.close(fig)
    return base

CAPTION = r'''Temporal re-identification performance under per-session training (PST) and cross-session transfer (CST) versus elapsed time between the latest labelled reference session and the test session. Points show means and error bars show sample standard deviations across five fold-level means after averaging three random seeds. PST includes ten forward session pairs; CST includes the six matched post-adaptation pairs. All evaluations use the full 311-identity gallery and five query images per test fish.'''


def export_data(rows, out):
    path = out / 'temporal_performance_plot_data.csv'
    fields = ['source_session','test_session','source_raw','test_raw','elapsed_days',
              'pst_mean_pct','pst_sample_sd_pct','cst_mean_pct','cst_sample_sd_pct',
              'cst_minus_pst_pp_from_reported_means','matched','n_folds','n_seeds']
    with path.open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(dict(source_session=f'S{r.source}',test_session=f'S{r.target}',
                source_raw=SESSION_RAW[r.source],test_raw=SESSION_RAW[r.target],
                elapsed_days=r.days,pst_mean_pct=f'{r.pst_mean:.2f}',
                pst_sample_sd_pct=f'{r.pst_sd:.2f}',
                cst_mean_pct=f'{r.cst_mean:.2f}' if r.matched else '',
                cst_sample_sd_pct=f'{r.cst_sd:.2f}' if r.matched else '',
                cst_minus_pst_pp_from_reported_means=f'{r.cst_mean-r.pst_mean:.2f}' if r.matched else '',
                matched=int(r.matched), n_folds=5, n_seeds=3))
    (out/'figure_caption.tex').write_text(CAPTION+'\n',encoding='utf-8')
    return path


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out-dir', type=Path, default=OUTPUT_DIR)
    p.add_argument('--verify-tex', type=Path, default=VERIFY_TEX)
    args=p.parse_args()
    rows=sorted(RESULTS, key=lambda r:r.days)
    validate_results(rows)
    sha=verify_tex(args.verify_tex,rows) if args.verify_tex is not None else None
    args.out_dir.mkdir(parents=True,exist_ok=True)
    data=export_data(rows,args.out_dir)
    base=plot_results(rows,args.out_dir)
    manifest={
        'source':SOURCE_VERSION, 'adopted_cst':ADOPTED_CST,
        'verified_tex_path':str(args.verify_tex) if args.verify_tex else None,
        'verified_tex_sha256':sha, 'n_pst_pairs':10,'n_cst_pairs':6,
        'session_days':SESSION_DAYS,'seed_values':SEEDS,
        'fold_test_fish':FOLD_TEST_FISH,'gallery_identities':311,'queries_per_fish':5,
        'uncertainty':'Sample SD of five fold means, after averaging three seeds; no CI inferred.',
        'data_precision':'Reported manuscript values rounded to two decimals. Differences use these rounded means.',
        'x_axis':'Elapsed days since latest labelled/gallery session, not days since S1.',
        'visual_offset_pt':0, 'design':'Exact-day points; two method encodings; no gridlines, connecting lines or annotations','no_interpolation_or_extrapolation':True,
        'figure_width_mm':FIGURE_WIDTH_MM,'figure_height_mm':FIGURE_HEIGHT_MM,
        'png_dpi':PNG_DPI,'tiff_dpi':TIFF_DPI,
        'matplotlib_version':matplotlib.__version__,'numpy_version':np.__version__,
        'data_csv_sha256':hashlib.sha256(data.read_bytes()).hexdigest(),
        'figure_files':[base.with_suffix('.'+e).name for e in ('pdf','svg','png','tiff')],
    }
    (args.out_dir/'figure_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    for r in rows:
        cst=f'{r.cst_mean:.2f} +/- {r.cst_sd:.2f}' if r.matched else 'not evaluated'
        print(f'{r.pair:9s} {r.days:3d} d | PST {r.pst_mean:6.2f} +/- {r.pst_sd:4.2f} | CST {cst}')
    print(f'[OK] 10 PST and 6 CST pairs; outputs: {args.out_dir.resolve()}')


if __name__=='__main__':
    try:
        main()
    except (ValueError,OSError) as exc:
        print(f'[ERROR] {exc}',file=sys.stderr)
        raise SystemExit(1)
