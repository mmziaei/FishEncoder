#!/usr/bin/env python3
"""Optional OBB + eye + FishEncoder control; inference only, no training."""
from _release.common import ROOT, ARCHIVE
from experiments.frame_control import run_automatic_frame_control as control
from experiments.frame_control.integration import preflight


def parser():
    p=control.parser()
    # Existing public repository has its original native modules under _research.
    for option in p._actions:
        if option.dest=='repo_root':
            option.required=False;option.default=ARCHIVE
        if option.dest=='gallery_root':
            option.required=False;option.default=ROOT/'data'
    p.add_argument('--trust-checkpoints',action='store_true',help='Explicit permission to load your trusted local PyTorch/YOLO weights')
    p.add_argument('--reid-sha256',help='Expected original weight hash; required for a native CST checkpoint outside the frozen catalogue')
    p.add_argument('--obb-sha256',help='Expected original OBB weight hash, when independently recorded')
    p.add_argument('--eye-sha256',help='Expected original eye weight hash, when independently recorded')
    p.add_argument('--verify-publication-gallery',action='store_true',help='Check the exact S03-S06 gallery image paths and bytes against the original data manifest')
    p.add_argument('--preflight-only',action='store_true',help='Verify paths and hashes without loading weights, decoding video or creating an output directory')
    return p


def main(argv=None):
    a=parser().parse_args(argv)
    control.validate_args(a)
    preflight(a)
    # Check the expected video input scope even in preflight-only mode.
    vs=control.videos(a.videos)
    print(f'[CONTROL] {len(vs)} input video(s)',flush=True)
    if a.preflight_only:
        print('[PASS] Read-only preflight; no inference or output created.')
        return
    control.evaluate(a)


if __name__=='__main__':main()
