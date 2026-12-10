#!/usr/bin/env python3
"""Cross-session transfer: the nine manuscript-facing validation configurations.

All models are existing locked checkpoints; this file never starts training.
S8 validation: all nine candidates. S9 test: adopted CST and replay-only, or
`--variant matched` for PST, fresh-only, joint training, replay and adopted CST.
Original training algorithms and historical locks remain byte-identical in _research/.
"""
from _release.common import ADOPTED
from _release.weights import load_index
from _release.evaluation import cli

# One public configuration registry. Exact parameters are derived from the
# original experiment designs (not reimplemented or inferred from test scores).
CST_CONFIGURATIONS = (
    ('fresh_replay', 0., 'constant', 'none'),
    ('kd_original', .1, 'constant', 'all'),
    ('kd_decay', .1, 'decay', 'all'),
    ('kd_reliable_decay', .1, 'decay', 'all'),
    ('kd_age_reliable_decay', .1, 'decay', 'all'),
    ('kd_cross_session_decay', .1, 'decay', 'all'),
    ('kd_low_strength_decay', .06, 'decay', 'all'),
    ('kd04_decay50', .04, 'decay', 'all'),
    (ADOPTED, .06, 'decay', 'replay_mean'),
)
# The detailed reliability/recency/cross-session settings, hold/end epochs,
# original path mappings and frozen hashes are stored in models/model_index.json.
# Fresh+replay has no KD. All decays hold for epochs 1-10, end at epoch 50.
# Age-reliable S04 intentionally references the exact reliability-decay checkpoint.

if __name__=='__main__':
    saved=load_index()['cst_configurations']
    if tuple((x['id'],x['alpha'],x['schedule'],x['scope']) for x in saved)!=CST_CONFIGURATIONS:
        raise RuntimeError('CST registry differs from archived experiment designs')
    cli('cst')
