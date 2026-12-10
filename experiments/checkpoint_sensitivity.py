#!/usr/bin/env python3
"""Public entry point for checkpoint_sensitivity; report, plan or evaluate existing weights only."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from _release.evaluation import cli
if __name__=='__main__':cli('plateau')
