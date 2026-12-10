#!/usr/bin/env python3
"""Regenerate all available manuscript-facing tables from archived evidence. No GPU or models required."""
from pathlib import Path
import argparse
from _release.common import ROOT,verify_archive,reproduce
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'results_regenerated');a=p.parse_args()
    print(f'[SOURCE] {verify_archive()} original protected files verified')
    reproduce(a.out)
