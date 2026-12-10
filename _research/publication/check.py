"""Verify the original source bytes and/or the exact external dataset."""
import argparse
from .common import verify_sources, verify_data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root',help='Optional data directory for exact image-byte audit')
    a=p.parse_args()
    print(f'[PASS] {verify_sources()} original source/reference/upstream/test files unchanged')
    if a.data_root:
        print(f'[PASS] {verify_data(a.data_root)} original ROI image files match by path, size and SHA-256')

if __name__=='__main__': main()
