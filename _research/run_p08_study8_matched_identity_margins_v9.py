#!/usr/bin/env python3
"""P08 v9: August centroid margin, matched box-and-jitter plot, uniform ROI atlas, Nature-style failure grid.

Inference-only retrospective diagnostic for COMPAG revision. No training,
checkpoint selection or modification of any previous output. Uses the exact
archived 45 PST and 45 CST weights, original preprocessing and evaluator,
all six matched pairs, 5 folds, seeds 42/123/2026. Historical Study 8 selection
record is preserved: the adopted configuration is not its locked primary.

Run from the existing repository using the original CUDA environment.
CLI: --mode all (all figures + atlas) | plot (cache-only) | failure-plot (cache-only failure figure) | stepwise (legacy R4 only) |
stepwise-plot | plan | audit | self-test. V2-V5 stored the score-fused margin
but not the query-centroid norm. V6 therefore computes both margins from the
same original embeddings in fresh inference, then resumes from verified V6
caches. V9 also reads exact compatible V6-V8 caches; no model is retrained. Historical outputs remain read-only.
"""
from __future__ import annotations

import argparse
import contextlib
from dataclasses import asdict
import csv
import gc
import hashlib
import importlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path

# ======================= PYCHARM SETTINGS =======================
PROJECT_ROOT = Path('/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2')
PST_ROOT = PROJECT_ROOT / 'outputs' / 'reviewer_three_seeds_parallel'
STUDY8_ROOT = PROJECT_ROOT / 'outputs' / 'study8_cst_refinement_v1'
STUDY8_TEST_ROOT = PROJECT_ROOT / 'outputs' / 'study8_cst_refinement_test_v1'
DATA_ROOT = PROJECT_ROOT / 'data'
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'revision_P08_study8_replay_restricted_margins_v9'
MODE = 'all'  # stepwise | all | plot | stepwise-plot | plan | audit | self-test
DEVICE = 'cuda:0'
FAILURE_SEED = 42  # fixed, not selected for favourable results
FAILURE_NEAR_ZERO = 0.02  # cosine-score units; descriptive examples only
# ===================== END PYCHARM SETTINGS =====================

os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
ENCODER = 's8_mixstyle_gem_bn'
ADOPTED_CST = 'kd06_replay_mean_decay50'
PROTOCOL = 'P08_v6_native_score_fusion_and_august_normalized_centroid_margin'
CENTROID_MARGIN_DESCRIPTION = 'cosine(normalized query centroid, correct normalized gallery centroid) minus maximum cosine to incorrect gallery centroid'
FUSED_MARGIN_DESCRIPTION = 'mean of five query-to-correct-gallery-centroid cosine scores minus maximum mean score to incorrect gallery centroid'
MARGIN_EPS = 1e-12
CAUTION = (
    'Retrospective diagnostic of the adopted configuration. The historical Study 8 locked primary was kd06_decay30, not the adopted recipe. Previously observed test data and archived pool/support content overlap limit independence. No selection is performed here.')
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
SESSIONS = ('S03', 'S04', 'S05', 'S06', 'S07')
STAGES = SESSIONS[1:4]
DAYS = dict(zip(SESSIONS, (0, 29, 59, 101, 122)))
DISPLAY = dict(zip(SESSIONS, ('S1', 'S2', 'S3', 'S4', 'S5')))
PAIRS = sorted([(s, t) for s in STAGES for t in SESSIONS[SESSIONS.index(s) + 1:]],
               key=lambda pair: DAYS[pair[1]] - DAYS[pair[0]])
METHODS = ('PST', 'CST')
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
REFERENCE = json.loads(
    r'''{"adopted_candidate":{"alpha":0.06,"cached":false,"end":50,"hold":10,"id":"kd06_replay_mean_decay50","label":"KD 0.06 on replay; active-sample mean","recency":false,"reliability":false,"schedule":"decay","scope":"replay_mean"},"archive_provenance":{"matched_controls_sha256":"135b46e8dd9ad26bb7b13d1f846b4897c583560a89fcecba3434fce1b953f3cc","pst_full_test_sha256":"4da42d80b6531375a1f8499883e0a67abccd18bb1589d118d0da02e5002b08da","study7_archive_sha256":"55f931ded8a3a15047ac5e62f4194dfb71cc966442c0cb6dad47ca2efca6c8ec","study7_full_test_sha256":"6f18e644c0d128c6134978253ebc329253fe439590f5d1e78895e1c1297e2817","study7_validation_sha256":"c89294870fd97f2d1e472bdb0a1782d1bca8a0ac46d003f096ac9aaa09167a9e","study8_archive_sha256":"afacd491f343c6a524d4a07afb3dfc9a027a5f05f270b162e0c78b0832c36d9f"},"archived_versions":{"numpy":"2.4.6","opencv":"5.0.0","pillow":"11.1.0","timm":"1.0.15","torch":"2.5.1+cu121","torchvision":"0.20.1+cu121"},"base_code_hash":"ca20dfa8ce7c0ea03962f8af1b8f9a541263504379deb3d171e9a23b999988ac","checkpoints":{"CST/123/1/S04":{"epoch":169,"sha256":"47d4c3da61384bec6770c35ca4a47be15438f4a9be3bd125d7dd83607c81026c"},"CST/123/1/S05":{"epoch":66,"sha256":"492dee2a73e7559fa5cdd06e8e3b8ee48c22d5a1e269097087ed1dbe22261e2c"},"CST/123/1/S06":{"epoch":89,"sha256":"a9496738a2cc1330d13a4507a9b4bf1c0b29d3bf1ce4bb79c472f5f7a6dfba19"},"CST/123/2/S04":{"epoch":104,"sha256":"423a4c8a51fd4d747ca46ce454ccc2269d16260d5ca11251913ddacaf4bcb037"},"CST/123/2/S05":{"epoch":87,"sha256":"3ebe3fc5dd3fbf9e5f3d54c046d062541492702692958afce814371b84a13420"},"CST/123/2/S06":{"epoch":71,"sha256":"f889a5a5bf8a5f5105ebfbd5b1817c8d71b9c66acf082f5ffb53d873973c30c2"},"CST/123/3/S04":{"epoch":218,"sha256":"12317427b5eed5ea9dd7ca1e8db0e094589713b8a0bf221f9388f7c96002e223"},"CST/123/3/S05":{"epoch":59,"sha256":"2695d2cd5d3f8261343dde78236490e794b3df084fd8603c7b4f3b786a23cb50"},"CST/123/3/S06":{"epoch":89,"sha256":"125ee5f79d4ce92ec4e1423b1d8b59c8519caa80b7087caaa15badc25c92a3aa"},"CST/123/4/S04":{"epoch":203,"sha256":"328e948a4d7663ac1a5383355dc06e5f29d55b15d63137dd022f437aa80e7cf3"},"CST/123/4/S05":{"epoch":82,"sha256":"8176e10db8fb2e82f75c8a5e842323baaa8a79604909da46d7cf927049e08478"},"CST/123/4/S06":{"epoch":124,"sha256":"a45b4c130ac9c9db59caf0ae0e4d44dc9e57f36728e6e359dcdae8bed327fec5"},"CST/123/5/S04":{"epoch":92,"sha256":"c20df9190d8027b2b5a2865e8b11121a7ee55339e2cf6318c0af1c52d265dc22"},"CST/123/5/S05":{"epoch":77,"sha256":"04b43c1989629c6cc1e35bf1c841836a28128e769b252daf4d420930bc9fcaf7"},"CST/123/5/S06":{"epoch":76,"sha256":"3b57efa3e15bd217dc986b07eb57c03939e1b89e11fcd4e029703c52fabf3573"},"CST/2026/1/S04":{"epoch":102,"sha256":"7102887f5057033f8758f6af8bdb5a2a333e29c033b84d0d4d597b4c98394683"},"CST/2026/1/S05":{"epoch":53,"sha256":"c57b4e22319a531fab810fc044c48162be4ffd4debdc99d03ee259da3558c7aa"},"CST/2026/1/S06":{"epoch":69,"sha256":"7469d9adad08aed8594428e0a869ebc1bfd22fbe26a3cdf2a7ca172aaa18d848"},"CST/2026/2/S04":{"epoch":128,"sha256":"b3eeec545c219fcfbb1592b021708ec0ff9c623258d131a22900d15d592c5f86"},"CST/2026/2/S05":{"epoch":101,"sha256":"b33f19fc0a586d6b9c768b6d9d6052d7e1291a668a980e159399b69868179d07"},"CST/2026/2/S06":{"epoch":56,"sha256":"03c7619363bc8314e06703ea833641bbb17d161757195e794fba9bb929bc287a"},"CST/2026/3/S04":{"epoch":102,"sha256":"48ae95fcec8a4405d9c1224c1e323717347b36e1f1b02c720006575cf925e464"},"CST/2026/3/S05":{"epoch":53,"sha256":"b1570459a3b18ae1779018f46a983e9e73b3c8f7392190ab25180a03aae4dd58"},"CST/2026/3/S06":{"epoch":107,"sha256":"a0ea90e9b011b04e7e1234ec26d9b110b9018c8df996d7dfa82319d364324707"},"CST/2026/4/S04":{"epoch":101,"sha256":"a5dde36c2c2fc6f49fd308e30e77ac765fd3eaf5174ffe8987774a4c05e10923"},"CST/2026/4/S05":{"epoch":75,"sha256":"ef1eee30ff252525eb438631a0107c8b7afde25855ca0c49c5007fbe630288a8"},"CST/2026/4/S06":{"epoch":84,"sha256":"f33e0aa543021c812a3fc1b447d3c791e1547a7445bb3dfe5ae04f0d02343294"},"CST/2026/5/S04":{"epoch":102,"sha256":"36068e549885bae08dc8f1718e36fe2c94c69890d46fb7e3cbad8851b256aa54"},"CST/2026/5/S05":{"epoch":53,"sha256":"42ffebbc54219ed8028186ed920a72b014703e7c62557a1fa8e13d6c7db0031a"},"CST/2026/5/S06":{"epoch":98,"sha256":"b4ef9997f3e7d788372e1ead9e361b00e31afc6fd52643b923296c96f1a62bfa"},"CST/42/1/S04":{"epoch":107,"sha256":"4196258074335e81ee589f793a5349b3c2a52f4dd0cfb0c32afb56340e7eee3c"},"CST/42/1/S05":{"epoch":107,"sha256":"ce0bb93d32cc76a6a2b7a5f5fe83b3843000dfa506f28bb1c443784c9cfcbec6"},"CST/42/1/S06":{"epoch":92,"sha256":"522dc3c15ca0f095e84f222aa0c2b3c6dcca42fb86fbf85945269ba1afd853e7"},"CST/42/2/S04":{"epoch":134,"sha256":"b85bfe62021d6ae81cbceaed620cc9a93e8734787e6f738d85a238d644374b15"},"CST/42/2/S05":{"epoch":95,"sha256":"d209a1f0c81bb0f29329b77769c40efe6c0d4557c40af9b1d65b35cf8f2dea74"},"CST/42/2/S06":{"epoch":70,"sha256":"e019c255b539fa652e181e793d95bc580aa0b7633bca2daf1ae8cefcb7d1d035"},"CST/42/3/S04":{"epoch":109,"sha256":"1e9a357a034f051ae8411c32d16ec4a0a8b2abd3162098ec19d658b4ed163144"},"CST/42/3/S05":{"epoch":59,"sha256":"a2e0ae9212de4d21bf823add614b34199610a3c2bfd40dcdc001586e7828dc71"},"CST/42/3/S06":{"epoch":50,"sha256":"7b5f5b47cf2a9ebd67231bf9c95efe4f882f8d8513a21102f6a68991a9d1368e"},"CST/42/4/S04":{"epoch":107,"sha256":"52b14bb3cebeb1710b158b6c3f5e0685e02d775c11472add6d6054dd34dbbeae"},"CST/42/4/S05":{"epoch":117,"sha256":"75de0389936dcb925633824b2982aa8f64358b85060c39e149832ce929d7db9d"},"CST/42/4/S06":{"epoch":94,"sha256":"1cfc487239595f5c15cdf149035e5a93cf5067c7154ef0c075df608ba098f17e"},"CST/42/5/S04":{"epoch":102,"sha256":"e1caad05ca611e36856b2f6bb2e755629bbe822c3702bd81f66dac195ee3f4c3"},"CST/42/5/S05":{"epoch":118,"sha256":"87067749c1fdd13b72260cb2e7e542d655e75d09e3c8ef88e8e7df89bd05b424"},"CST/42/5/S06":{"epoch":71,"sha256":"bfceffacb1d1c99aa0dbc8b2f7993d1d6f227121502f71c42b3674d8cba3f07b"},"PST/123/1/S04":{"epoch":100,"sha256":"84784d31b18db0e7dfdb33659fd0602dbcf3312136d86a1e35d067be89fa3ea1"},"PST/123/1/S05":{"epoch":193,"sha256":"6d892e23c9d0cde03312d2ca52656c30306992f68ff95c221aa0e66d9d2a1efe"},"PST/123/1/S06":{"epoch":182,"sha256":"c381578aa9df5ff05ff4eb9af8570b6a8aac8caa4da0618df417cbb1ea9dbd23"},"PST/123/2/S04":{"epoch":52,"sha256":"f39a7809d55f534615ca5119fed46894310eb9adb4a2e6b7c1e3bf11b98f7f0c"},"PST/123/2/S05":{"epoch":111,"sha256":"7f6858c429903e18f93c237087be7c970960656ec9b89f5b2958439331d7298f"},"PST/123/2/S06":{"epoch":292,"sha256":"47c2a684cf35d410b4178ba878592df22f987b0116414c6c69312200733661f3"},"PST/123/3/S04":{"epoch":246,"sha256":"eac80656795e7a940a6406968c97ea96432eecbe0623e5edbb5a05a5d2f9f00e"},"PST/123/3/S05":{"epoch":193,"sha256":"e66a71b519b86454d85633ba78d52c62e780a55dbcdb114c361f4830c4b7c018"},"PST/123/3/S06":{"epoch":126,"sha256":"d8b4a0ebab7fbcdd510d8c0329a302eb6b7c00289b1d187368eb62b9921a60db"},"PST/123/4/S04":{"epoch":99,"sha256":"b52f7e44d87ef7a8c8d286dab54d3cffdfb554f5582ac84f706557aea1206a0e"},"PST/123/4/S05":{"epoch":222,"sha256":"0068cf7e213d639d020a9c2d3eab26cbea555a6fc6d631c75e655091cb2fc7b3"},"PST/123/4/S06":{"epoch":222,"sha256":"77eb6ed17e06fd70423d05f357a2f664ce3ea2d513930ae54b320c65d0c32359"},"PST/123/5/S04":{"epoch":111,"sha256":"8b94d677ecf5c308ad06732980e0e3c0f2fa8acb962c3d27be023fe50de254ca"},"PST/123/5/S05":{"epoch":95,"sha256":"1188a94bcd5b9091a3a2a251bf3d989b60c3db745947356ddbab527cf655d5a7"},"PST/123/5/S06":{"epoch":87,"sha256":"b7271909da82b1be666c2d100846dd878e1ea5b617a539731d1cd03eee154e1a"},"PST/2026/1/S04":{"epoch":97,"sha256":"6638b192272613fd20e35ad7bd1153191f9d5085579f6395400d80849fef44d0"},"PST/2026/1/S05":{"epoch":210,"sha256":"2314cdae77f7f68bc9496ad46e7e803c995d92d7458a73b501228708448c0b45"},"PST/2026/1/S06":{"epoch":239,"sha256":"f8d6a9e5a5904db8ff1494bac13532f4a37b111cccad6feb4c6503978d0492e0"},"PST/2026/2/S04":{"epoch":40,"sha256":"f628b18383744b55b77f1d465cbf30a5c3421e0290d81ee3702ee070436c2cfb"},"PST/2026/2/S05":{"epoch":144,"sha256":"bf9a91acbf623e8bbb427e5a7e01599b3f64febc8800ffb13ce4c34dd1cdb3b2"},"PST/2026/2/S06":{"epoch":79,"sha256":"df105787c20924babbf089f7e8cc8c7f21bbd4361fa890f8c9fa97963b094e67"},"PST/2026/3/S04":{"epoch":122,"sha256":"4b3ad311ab8ff8cfdd02e65518898ff22f69b489c6b922103f685142cbb8e801"},"PST/2026/3/S05":{"epoch":294,"sha256":"82bc881f80c142079f03f87069539d1672f24dbf60c72fa1d0cb2d37d3404041"},"PST/2026/3/S06":{"epoch":131,"sha256":"ac73e03764274d286d9e591074c75b5f4d16d081d8f5907f45049b7a2a66d862"},"PST/2026/4/S04":{"epoch":46,"sha256":"94e534c7b414395d87f6f41c9e60e70c5a114e95e602beb2681cc15a415a5a1b"},"PST/2026/4/S05":{"epoch":238,"sha256":"01d39795030d92c5bbdb27ea1142290133b6368acef072293c2b254d4ecf6742"},"PST/2026/4/S06":{"epoch":120,"sha256":"03d6cfdd200d678946e7a43103bffcb87d66200da258bfe66552f7946eb66a4d"},"PST/2026/5/S04":{"epoch":85,"sha256":"a2b2517bb3bab61ce41bdc46e2a4b5ea20d56edb8249d9330d1059b32743ebc9"},"PST/2026/5/S05":{"epoch":266,"sha256":"8fc66cc55005e5313b829dbc97068024ee07082fadecacd90c5111f5e771b5e6"},"PST/2026/5/S06":{"epoch":241,"sha256":"d222a62a06d89c6b803305377895327dab45001549a4b101050f2c95bcbffa21"},"PST/42/1/S04":{"epoch":113,"sha256":"ba68869825881cbdde029839996690df687f826817ed5a18c5c073e938eefc1d"},"PST/42/1/S05":{"epoch":68,"sha256":"8f8b18a42b2e77ea8b0638fcd7a7652a4159d22fce7e3ce036567cef2e99b8c8"},"PST/42/1/S06":{"epoch":138,"sha256":"6e43e6789d78098c94409c26409763cce2cd7b3e52b8da8ff8c1ce03d2239438"},"PST/42/2/S04":{"epoch":51,"sha256":"b2f20da7c5712801eaeb6b652ddd5c01457d6879cbfdac2bd0d0c83e85bcebbc"},"PST/42/2/S05":{"epoch":43,"sha256":"f02538e48a55442f1fd2c0e20cd9d38f25e44e18a2d078e617a2e173c2fdaec2"},"PST/42/2/S06":{"epoch":237,"sha256":"88f872bd8245571f6eda5815e81421876b8a3f07354c5c59508c9e5781a65c0a"},"PST/42/3/S04":{"epoch":91,"sha256":"41a689f6ce94ebbd602eccdf860394bd7c569aa64c8429c0b55ab4774a162139"},"PST/42/3/S05":{"epoch":117,"sha256":"16d04da6be6ac6351865603bdb8f5e2c0e70535dcfc6cf3755947d41061b7f34"},"PST/42/3/S06":{"epoch":196,"sha256":"9d419be080d52c216396afe1022331467cc9910a0a449695b18a23ff1df43dd0"},"PST/42/4/S04":{"epoch":113,"sha256":"e8dd9d25559f639864f6308e9766ea90ef4dc2e87332e76e2d2a9e62919c6992"},"PST/42/4/S05":{"epoch":256,"sha256":"8cbfdea8791aa06e82c575c1862d861fa8f0b8466057291633e878b4e3c1acb6"},"PST/42/4/S06":{"epoch":199,"sha256":"d40f5b08c8a4562ec3a41dfe28fec47e3ac5b2330c2fb1b852522ec732888f43"},"PST/42/5/S04":{"epoch":172,"sha256":"8bc605faed44122ccefbafa2829ca35616cb8fba654252f44d322920426da924"},"PST/42/5/S05":{"epoch":97,"sha256":"caa27f32106913b58a8a0f548765bb1ed09ea032452225e422e5e79aae9fc5f6"},"PST/42/5/S06":{"epoch":145,"sha256":"1d2cf32c7e4249a9a50add36263cecbe66875f2d731b7dcd7c18b2624c836893"}},"dataset_digest":"22bfe536ff3264c882e7c9c97a648d29c52449354ff69b232c1b0ebef369dbbf","dataset_images":15550,"dataset_manifest_sha256":"def20bbdb418356816bbf9c53e62063da4937fcb342c2246a3554e8feb1fb4b0","design_sha256":"f4acb3f49abb603bb600868af651033f8fd5b1f3b521f17ee33ac397ad1bd01b","device_name":"NVIDIA A100 80GB PCIe","fast_s8":true,"historical_selection":{"caution":"Retrospective fixed-validation selection; previously observed test results. Only kd06_decay30 is the primary validation-selected configuration. All other new candidates and test rankings are exploratory, not selection rules. Nominal paired 95% t intervals use five fold differences (df=4), after averaging seeds and matched session pairs. Overlapping training folds and recording sessions limit independence. No multiple-comparison adjustment.","checkpoints":{"runs/seed_0042/kd04_decay50/fold_01/S04":"24abf7c685212a678b5206e9e27368dd017bb796eb95c0f0562c795bd131cc6d","runs/seed_0042/kd04_decay50/fold_01/S05":"29a95b4c41faf79944907986146c8f9de730e6c1402fe3e97e132ccb2227a6fa","runs/seed_0042/kd04_decay50/fold_01/S06":"241b441f1c6262d1489dfb0a4312ee569bec3a35f39ed8dbb16819cd137ddea2","runs/seed_0042/kd04_decay50/fold_02/S04":"d7b3950e5e72c65ac1e56cb7371e06d5b2066040e5e07536009ac45e8ab4ca0d","runs/seed_0042/kd04_decay50/fold_02/S05":"21f05b9fab030d2ce00d389886bd687881deceaf546ad65c2259524e71863d97","runs/seed_0042/kd04_decay50/fold_02/S06":"84ff39c2d6635c41f363145e03e012b11a2a42528d8dd689addff4d66bdf25e3","runs/seed_0042/kd04_decay50/fold_03/S04":"10c658c0a2fbce06a62f60c2a8f9e0efb211fba3c352d2e9ae2f1e3385e8da13","runs/seed_0042/kd04_decay50/fold_03/S05":"62e25fab3c497ff3fb83a4314fd8d40cd38c0a24418ea15a61dc225edc934cd7","runs/seed_0042/kd04_decay50/fold_03/S06":"64eb5c503da932853dc02d400ced4a2e51c957f08a81408334aa26c00303af7c","runs/seed_0042/kd04_decay50/fold_04/S04":"a8e5926f0411f2cffeadc0ceb4a12c24b50179da9a2fc4e79eea211741dda2e4","runs/seed_0042/kd04_decay50/fold_04/S05":"125b49ad563abe3fdf87a490e9da3c3952dba457ce2724d827c042b7b3f9a3a2","runs/seed_0042/kd04_decay50/fold_04/S06":"d889c5e4fdeef1a04602141936e4b8947fbf88420456b76050deaaffc0e7a744","runs/seed_0042/kd04_decay50/fold_05/S04":"338b16ac146ea5a4ba6b114a354f4a9b5317b18a8ccf6f45fb508621a3c4023a","runs/seed_0042/kd04_decay50/fold_05/S05":"9cb2f649a99622012d250d8b8814256557b3a46337ac50aa7f9afc8ca1e0dfac","runs/seed_0042/kd04_decay50/fold_05/S06":"1ed3835d7532fc818a16def484171b5bb7cc9a0ef0a69579182f9bc8142b04ae","runs/seed_0042/kd06_decay30/fold_01/S04":"4bd4bb69900fe092b3525a5885a443e0e0e86f19c018419787624fbde264f8ff","runs/seed_0042/kd06_decay30/fold_01/S05":"5f9882448810e82cf67a64bb65410e3677ca778eb3797087faa18a5c1c63fb4d","runs/seed_0042/kd06_decay30/fold_01/S06":"0ef13763dab8ab2048fbaedbb3f292deed010a3d23635241b4ff7a4e977ebb81","runs/seed_0042/kd06_decay30/fold_02/S04":"11e22842a4dcb83b1ce13bc6344fc9fef073ce809c5e8fe1d17b70f6d5fdb967","runs/seed_0042/kd06_decay30/fold_02/S05":"b8796df56ec39d26e54ed3fa7df80b80933d1eaba7164dbdf7556081958c4e40","runs/seed_0042/kd06_decay30/fold_02/S06":"0905b8c0dc25f91446d4ac2bfe233ec73534748fe2d014680d03e49e6715d6a4","runs/seed_0042/kd06_decay30/fold_03/S04":"34f8c2663ab20a8ca8cc8c28adaddae399fce946302863c50accc8c4996f6553","runs/seed_0042/kd06_decay30/fold_03/S05":"a524b49d621da0055247c11a0e26aa0dbd090a1c42121f5266a81d82f6cb18b1","runs/seed_0042/kd06_decay30/fold_03/S06":"5bdbc9fc20d5bf03aba66006b17cb4b69ec3d53966733afbf15cfac41c2592fe","runs/seed_0042/kd06_decay30/fold_04/S04":"b249ce0e2e152b85b54db593ce851f9981aa7f76fb76b0ee69935cecfd9f26f6","runs/seed_0042/kd06_decay30/fold_04/S05":"044d61c8ee4c44d5c4f746643c5bd89526288495748305d77ead4c5436de32af","runs/seed_0042/kd06_decay30/fold_04/S06":"ee1868281541b801b25c8177c9b139113799d980a93017bea535708923e62586","runs/seed_0042/kd06_decay30/fold_05/S04":"b8d8f6c990ef62585a5105dbc5ec1462ffcff8b5bdb05edf5d5e324ccefc04f5","runs/seed_0042/kd06_decay30/fold_05/S05":"997d4f6f1001c61de0a688cce10a6c8e8b4cd24682fa13aa14b84889aeeb8c8f","runs/seed_0042/kd06_decay30/fold_05/S06":"b7a33cab82a0320e6134e51d1483ca41a915307e6c1073d9000bb7b399d93da0","runs/seed_0042/kd06_replay_mean_decay50/fold_01/S04":"4196258074335e81ee589f793a5349b3c2a52f4dd0cfb0c32afb56340e7eee3c","runs/seed_0042/kd06_replay_mean_decay50/fold_01/S05":"ce0bb93d32cc76a6a2b7a5f5fe83b3843000dfa506f28bb1c443784c9cfcbec6","runs/seed_0042/kd06_replay_mean_decay50/fold_01/S06":"522dc3c15ca0f095e84f222aa0c2b3c6dcca42fb86fbf85945269ba1afd853e7","runs/seed_0042/kd06_replay_mean_decay50/fold_02/S04":"b85bfe62021d6ae81cbceaed620cc9a93e8734787e6f738d85a238d644374b15","runs/seed_0042/kd06_replay_mean_decay50/fold_02/S05":"d209a1f0c81bb0f29329b77769c40efe6c0d4557c40af9b1d65b35cf8f2dea74","runs/seed_0042/kd06_replay_mean_decay50/fold_02/S06":"e019c255b539fa652e181e793d95bc580aa0b7633bca2daf1ae8cefcb7d1d035","runs/seed_0042/kd06_replay_mean_decay50/fold_03/S04":"1e9a357a034f051ae8411c32d16ec4a0a8b2abd3162098ec19d658b4ed163144","runs/seed_0042/kd06_replay_mean_decay50/fold_03/S05":"a2e0ae9212de4d21bf823add614b34199610a3c2bfd40dcdc001586e7828dc71","runs/seed_0042/kd06_replay_mean_decay50/fold_03/S06":"7b5f5b47cf2a9ebd67231bf9c95efe4f882f8d8513a21102f6a68991a9d1368e","runs/seed_0042/kd06_replay_mean_decay50/fold_04/S04":"52b14bb3cebeb1710b158b6c3f5e0685e02d775c11472add6d6054dd34dbbeae","runs/seed_0042/kd06_replay_mean_decay50/fold_04/S05":"75de0389936dcb925633824b2982aa8f64358b85060c39e149832ce929d7db9d","runs/seed_0042/kd06_replay_mean_decay50/fold_04/S06":"1cfc487239595f5c15cdf149035e5a93cf5067c7154ef0c075df608ba098f17e","runs/seed_0042/kd06_replay_mean_decay50/fold_05/S04":"e1caad05ca611e36856b2f6bb2e755629bbe822c3702bd81f66dac195ee3f4c3","runs/seed_0042/kd06_replay_mean_decay50/fold_05/S05":"87067749c1fdd13b72260cb2e7e542d655e75d09e3c8ef88e8e7df89bd05b424","runs/seed_0042/kd06_replay_mean_decay50/fold_05/S06":"bfceffacb1d1c99aa0dbc8b2f7993d1d6f227121502f71c42b3674d8cba3f07b","runs/seed_0123/kd04_decay50/fold_01/S04":"11ae140de6f5f5b1e208d95aeaa57ca03227fddff042cba83ffbb71a4d0bafc2","runs/seed_0123/kd04_decay50/fold_01/S05":"954c138affbd25b83be590b9430de764d5db1d4bc1b7b72decea59490d745349","runs/seed_0123/kd04_decay50/fold_01/S06":"85991745596d01a82655bb041465b692d4051793487f99e0ba63d79b053f98a0","runs/seed_0123/kd04_decay50/fold_02/S04":"2ef9feb76deb8002e6144c0e033e0fc56dae538908bd06d96ce1f98f71b1c19e","runs/seed_0123/kd04_decay50/fold_02/S05":"036f9c6d33eb6c2ea8006818ebddbfda00b196b5f413f77cd416b83abf36bc8c","runs/seed_0123/kd04_decay50/fold_02/S06":"75422e8920f3ba18121f559a29dc67671aeaffe63f2e0dd8e4f3f4c28ce3f14b","runs/seed_0123/kd04_decay50/fold_03/S04":"21d0169c386fcb208a9fa3e7769b9fea5cdcf9755a3ec1f38d76617fa88f5f97","runs/seed_0123/kd04_decay50/fold_03/S05":"83046e2d35d99b6767c0703d6653fae1b885bf86086a3218c7d06c3feaf730ce","runs/seed_0123/kd04_decay50/fold_03/S06":"208d256abc3534dfae30440ce2b99d9fec09c41094cc7137b8f4f5b385a42434","runs/seed_0123/kd04_decay50/fold_04/S04":"4779f6136a52271919d6dfedf255babf2e58fad1b9f392260627e80e0f6c8f96","runs/seed_0123/kd04_decay50/fold_04/S05":"9c664fd41b29f33143753fbd83813b21bee86db788cd7ded8ac5f58f188b7083","runs/seed_0123/kd04_decay50/fold_04/S06":"98b102422ff91a4d8114545bd74fb08b52a8d9174f3354811d73d0d972e343ea","runs/seed_0123/kd04_decay50/fold_05/S04":"e886be1185f7a924b3cd6cff6bca7768f090872004e40d6f2f04702af1c2340d","runs/seed_0123/kd04_decay50/fold_05/S05":"3eeaba668bd5afee0317c307fd0736f1cd18adebf4d8d580856bad0e88115891","runs/seed_0123/kd04_decay50/fold_05/S06":"e81224fa8a2b44c45fef38234bf9b033cbb1cad78364322e280e22aaf1daa8e3","runs/seed_0123/kd06_decay30/fold_01/S04":"d257564ac21f6682093a01e0e157f9c1784dbb9beda87ff7716edde2cc65fbe4","runs/seed_0123/kd06_decay30/fold_01/S05":"4b8efcfa0b3a5aebcb66cc3993e7a69fd1f7d6ed07f3fc62edc3cd3b8043b704","runs/seed_0123/kd06_decay30/fold_01/S06":"787e1c58cd6b7ce96dae455ff3da578dc411491f47126087112ced56a746c020","runs/seed_0123/kd06_decay30/fold_02/S04":"69c8f000511ecddfdfec25dc8001aec1ba9fe15333c97dd9d6fd31aa8d4a68a5","runs/seed_0123/kd06_decay30/fold_02/S05":"99f890b44d77ef9ba56c4f058e055257d990e5bc7a56ff5b3813a3e823c07e20","runs/seed_0123/kd06_decay30/fold_02/S06":"0bd0b219788a59780ca537adc9f255cd166a5214482a7da08421da31e7438382","runs/seed_0123/kd06_decay30/fold_03/S04":"227e6c9e95932fc7ec9942fb4e32d1d1992a8c2c58bf2857361218a6d8c36b49","runs/seed_0123/kd06_decay30/fold_03/S05":"cea8eb88c599193ccdfd3d37865192e18b587a7ed64736b523d0d4576d79302f","runs/seed_0123/kd06_decay30/fold_03/S06":"fa3a4e30a97128b2c7ddf26490f470665f5a3960982bc955f3c9e65f600aac63","runs/seed_0123/kd06_decay30/fold_04/S04":"b9e28f09b454f0586aa036e2607f86254ae5b8c5efae7fa44ab66ded433ccf28","runs/seed_0123/kd06_decay30/fold_04/S05":"a638dfdc3ec0eb77e366ad98d5c7f3ab5eea9130911806fff8fbd2cede397da0","runs/seed_0123/kd06_decay30/fold_04/S06":"a31e4e59fdbbd0d9cf8b24afe28559d2d07e7eaca33a07e9dbf219fe66b7a124","runs/seed_0123/kd06_decay30/fold_05/S04":"a9ad4100972e18333b194e3d7441e06c7f21d8942d46b4c33b3642f71048b971","runs/seed_0123/kd06_decay30/fold_05/S05":"980f62ac82dc0841edf86657871acd152774871ec21e8abe31fffd98c3c82a4b","runs/seed_0123/kd06_decay30/fold_05/S06":"d092273a3246ab84d378fd000f9a0dbd7d4243fe6d98d1aa783a947a4d7efc58","runs/seed_0123/kd06_replay_mean_decay50/fold_01/S04":"47d4c3da61384bec6770c35ca4a47be15438f4a9be3bd125d7dd83607c81026c","runs/seed_0123/kd06_replay_mean_decay50/fold_01/S05":"492dee2a73e7559fa5cdd06e8e3b8ee48c22d5a1e269097087ed1dbe22261e2c","runs/seed_0123/kd06_replay_mean_decay50/fold_01/S06":"a9496738a2cc1330d13a4507a9b4bf1c0b29d3bf1ce4bb79c472f5f7a6dfba19","runs/seed_0123/kd06_replay_mean_decay50/fold_02/S04":"423a4c8a51fd4d747ca46ce454ccc2269d16260d5ca11251913ddacaf4bcb037","runs/seed_0123/kd06_replay_mean_decay50/fold_02/S05":"3ebe3fc5dd3fbf9e5f3d54c046d062541492702692958afce814371b84a13420","runs/seed_0123/kd06_replay_mean_decay50/fold_02/S06":"f889a5a5bf8a5f5105ebfbd5b1817c8d71b9c66acf082f5ffb53d873973c30c2","runs/seed_0123/kd06_replay_mean_decay50/fold_03/S04":"12317427b5eed5ea9dd7ca1e8db0e094589713b8a0bf221f9388f7c96002e223","runs/seed_0123/kd06_replay_mean_decay50/fold_03/S05":"2695d2cd5d3f8261343dde78236490e794b3df084fd8603c7b4f3b786a23cb50","runs/seed_0123/kd06_replay_mean_decay50/fold_03/S06":"125ee5f79d4ce92ec4e1423b1d8b59c8519caa80b7087caaa15badc25c92a3aa","runs/seed_0123/kd06_replay_mean_decay50/fold_04/S04":"328e948a4d7663ac1a5383355dc06e5f29d55b15d63137dd022f437aa80e7cf3","runs/seed_0123/kd06_replay_mean_decay50/fold_04/S05":"8176e10db8fb2e82f75c8a5e842323baaa8a79604909da46d7cf927049e08478","runs/seed_0123/kd06_replay_mean_decay50/fold_04/S06":"a45b4c130ac9c9db59caf0ae0e4d44dc9e57f36728e6e359dcdae8bed327fec5","runs/seed_0123/kd06_replay_mean_decay50/fold_05/S04":"c20df9190d8027b2b5a2865e8b11121a7ee55339e2cf6318c0af1c52d265dc22","runs/seed_0123/kd06_replay_mean_decay50/fold_05/S05":"04b43c1989629c6cc1e35bf1c841836a28128e769b252daf4d420930bc9fcaf7","runs/seed_0123/kd06_replay_mean_decay50/fold_05/S06":"3b57efa3e15bd217dc986b07eb57c03939e1b89e11fcd4e029703c52fabf3573","runs/seed_2026/kd04_decay50/fold_01/S04":"9d27eed1f46fd10f2a18a5ab947fa4d43f6d57302c75098108e21d04cd73a2a7","runs/seed_2026/kd04_decay50/fold_01/S05":"76477d82cd1d79df915ad88ce30ef7c428c151c5341dcf175f3f28590751eabf","runs/seed_2026/kd04_decay50/fold_01/S06":"331425b17bf17db0a09c15aeeaa57ecb6d8ecc78d993ec2a88b6593fee556685","runs/seed_2026/kd04_decay50/fold_02/S04":"7e480a3f683ead911ae1756c379d42442b27520a6b78032826582db5e6e060ed","runs/seed_2026/kd04_decay50/fold_02/S05":"f8d32d81ae18f1cc3b14f539a5daf15e0e77de3109622c3797856a358d15ac33","runs/seed_2026/kd04_decay50/fold_02/S06":"3baff804bb59bd2f8fb1398e79ea1bf3694610c796b0a161ad750c2b3aafe12c","runs/seed_2026/kd04_decay50/fold_03/S04":"52bdb486b9118fbfdaac6b31e2033b1cef6788cf6a97a53c7731359ceb5fde4b","runs/seed_2026/kd04_decay50/fold_03/S05":"7f8457171da62cf92fc6b5dae80d99998e635b762716e82220a9cfee8c06d7e8","runs/seed_2026/kd04_decay50/fold_03/S06":"3fbbb011a9427f31f43a63bae90fc12307f378a9fc626088a8bc6d027b146e52","runs/seed_2026/kd04_decay50/fold_04/S04":"a88849b4e442e752cb918eeb006c72711edfc29a973d22649afc65f950a1a953","runs/seed_2026/kd04_decay50/fold_04/S05":"a4eb1c7ae11a480a644b9022bf11ea2ffad4049dd813f816a0fd66e580dc2ee4","runs/seed_2026/kd04_decay50/fold_04/S06":"7201a401a623958d16a220ffccee9d8fc1dfedb8bc783e054b716acf76950acf","runs/seed_2026/kd04_decay50/fold_05/S04":"6c3f4a2a31bce8be6bd015a2b5b2396fa00c365e0a0997192e6e358f4f276620","runs/seed_2026/kd04_decay50/fold_05/S05":"b6190f14180c6c9ed158d070248e31878c85b16bdad067307fee003b44f689fd","runs/seed_2026/kd04_decay50/fold_05/S06":"68a455e9c64360a22915e1f6e09b6889d42ff2347e2a5f2242ae0f26dbf9bbc6","runs/seed_2026/kd06_decay30/fold_01/S04":"f7ce93859d2b083dcd3ab4a87fbdf10f007caa8da2ffd768046d0d1a67615707","runs/seed_2026/kd06_decay30/fold_01/S05":"5114378fc3dd393d1d867755796630423234dff7d5b5c5f51639dc64cdb51b05","runs/seed_2026/kd06_decay30/fold_01/S06":"a4b8338ca244c66e73a58695f5e7c23c0256c145a93019fd6092d8341ec86b67","runs/seed_2026/kd06_decay30/fold_02/S04":"144ae67ce57db29ba1494d452aef3a5dfbdb1ad037f022bbb590052b23132d6b","runs/seed_2026/kd06_decay30/fold_02/S05":"511048933298ed26c6cecdd73dcce04cff898dc9a11dc98088935fb3633487ab","runs/seed_2026/kd06_decay30/fold_02/S06":"26122f31f876b1a20d90a8215a4190d4d3d3c3f589d354a1262460246e1992be","runs/seed_2026/kd06_decay30/fold_03/S04":"14b40548fc6999fc37545ab58ed5c23e2c66299be7229866479c8a3c2e844e37","runs/seed_2026/kd06_decay30/fold_03/S05":"dda6d8f92c32920bf740368f048b94fae07c1df746b72cf2ed613e016d8c6e1e","runs/seed_2026/kd06_decay30/fold_03/S06":"da94de1bd1a539eb3f36dfa0e02be92a126bb47cf2375ec586b0d9f4e58366ca","runs/seed_2026/kd06_decay30/fold_04/S04":"c110f2c001cf8e33b873ed7424c8135df14be211e91424d48f5a112cf9fec518","runs/seed_2026/kd06_decay30/fold_04/S05":"d304f6bcecaf864d068ac78e90eef3ccdaf23f8287cf2394090c969e89abffff","runs/seed_2026/kd06_decay30/fold_04/S06":"9ffab70c1bc094e32bd5614fae87b2da3580bbe3ed32b53d4994ffc655a22c49","runs/seed_2026/kd06_decay30/fold_05/S04":"0a1cb1003460690a5ba7068a81008be7962891d8d2bacce919f2d60653adc69b","runs/seed_2026/kd06_decay30/fold_05/S05":"4a9038d5506c5fdbca7436905451242b5ccb4b9b266145114ea8da6fd8005c71","runs/seed_2026/kd06_decay30/fold_05/S06":"3b2cbdd058cf8f3d56a6312aaab53bb211cf6f02bee2ebac1b55fa047714286d","runs/seed_2026/kd06_replay_mean_decay50/fold_01/S04":"7102887f5057033f8758f6af8bdb5a2a333e29c033b84d0d4d597b4c98394683","runs/seed_2026/kd06_replay_mean_decay50/fold_01/S05":"c57b4e22319a531fab810fc044c48162be4ffd4debdc99d03ee259da3558c7aa","runs/seed_2026/kd06_replay_mean_decay50/fold_01/S06":"7469d9adad08aed8594428e0a869ebc1bfd22fbe26a3cdf2a7ca172aaa18d848","runs/seed_2026/kd06_replay_mean_decay50/fold_02/S04":"b3eeec545c219fcfbb1592b021708ec0ff9c623258d131a22900d15d592c5f86","runs/seed_2026/kd06_replay_mean_decay50/fold_02/S05":"b33f19fc0a586d6b9c768b6d9d6052d7e1291a668a980e159399b69868179d07","runs/seed_2026/kd06_replay_mean_decay50/fold_02/S06":"03c7619363bc8314e06703ea833641bbb17d161757195e794fba9bb929bc287a","runs/seed_2026/kd06_replay_mean_decay50/fold_03/S04":"48ae95fcec8a4405d9c1224c1e323717347b36e1f1b02c720006575cf925e464","runs/seed_2026/kd06_replay_mean_decay50/fold_03/S05":"b1570459a3b18ae1779018f46a983e9e73b3c8f7392190ab25180a03aae4dd58","runs/seed_2026/kd06_replay_mean_decay50/fold_03/S06":"a0ea90e9b011b04e7e1234ec26d9b110b9018c8df996d7dfa82319d364324707","runs/seed_2026/kd06_replay_mean_decay50/fold_04/S04":"a5dde36c2c2fc6f49fd308e30e77ac765fd3eaf5174ffe8987774a4c05e10923","runs/seed_2026/kd06_replay_mean_decay50/fold_04/S05":"ef1eee30ff252525eb438631a0107c8b7afde25855ca0c49c5007fbe630288a8","runs/seed_2026/kd06_replay_mean_decay50/fold_04/S06":"f33e0aa543021c812a3fc1b447d3c791e1547a7445bb3dfe5ae04f0d02343294","runs/seed_2026/kd06_replay_mean_decay50/fold_05/S04":"36068e549885bae08dc8f1718e36fe2c94c69890d46fb7e3cbad8851b256aa54","runs/seed_2026/kd06_replay_mean_decay50/fold_05/S05":"42ffebbc54219ed8028186ed920a72b014703e7c62557a1fa8e13d6c7db0031a","runs/seed_2026/kd06_replay_mean_decay50/fold_05/S06":"b4ef9997f3e7d788372e1ead9e361b00e31afc6fd52643b923296c96f1a62bfa"},"exploratory_candidates":["kd06_replay_mean_decay50","kd04_decay50"],"no_test_based_reselection":true,"previously_observed_tests":true,"primary":"kd06_decay30","primary_locked_before_new_test_inference":true,"reference_id":"31f34198eedda63fce1adb0031f86722a13b9196193c5a7a268dc192fa275ce6","selection_metric":"strict temporal validation mAP@5; six pairs within seed/fold, seeds within fold, equal-weight folds","source_archive_hashes":{"matched_controls_sha256":"135b46e8dd9ad26bb7b13d1f846b4897c583560a89fcecba3434fce1b953f3cc","pst_full_test_sha256":"4da42d80b6531375a1f8499883e0a67abccd18bb1589d118d0da02e5002b08da","study7_archive_sha256":"55f931ded8a3a15047ac5e62f4194dfb71cc966442c0cb6dad47ca2efca6c8ec","study7_full_test_sha256":"6f18e644c0d128c6134978253ebc329253fe439590f5d1e78895e1c1297e2817","study7_validation_sha256":"c89294870fd97f2d1e472bdb0a1782d1bca8a0ac46d003f096ac9aaa09167a9e","study8_archive_sha256":"afacd491f343c6a524d4a07afb3dfc9a027a5f05f270b162e0c78b0832c36d9f"},"study8_design_hash":"d09a2de96bb9dc7ffbddcfd6bf3b7f735faf50fca95637f69f1b13e7bd8dbb5d","validation_mAP5_percent":{"fresh_replay":94.52357720508624,"kd04_decay50":94.32338813318357,"kd06_decay30":94.66470026427476,"kd06_replay_mean_decay50":94.662909665071,"kd_age_reliable_decay":94.38627068757224,"kd_cross_session_decay":94.27167529062962,"kd_decay":94.35846579168368,"kd_low_strength_decay":94.5956164235196,"kd_original":94.141548226246,"kd_reliable_decay":94.34345943940515},"version":"1.0.0-study8-locked-test"},"metrics":{"CST/123/1/S04/S05":{"image_mapr":0.9947724867623949,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/123/1/S04/S06":{"image_mapr":0.9175767193237939,"image_rank1":0.9682539682539683,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":0.9841269841269841,"rank1_single_query_centroid_gallery":0.9650793650793651,"rank1_single_query_individual_gallery":0.9682539682539683},"CST/123/1/S04/S07":{"image_mapr":0.8231640209943528,"image_rank1":0.873015873015873,"mean_score_rank1":0.9047619047619048,"rank1_five_query_centroid_gallery":0.9047619047619048,"rank1_five_query_individual_gallery":0.873015873015873,"rank1_single_query_centroid_gallery":0.8761904761904762,"rank1_single_query_individual_gallery":0.873015873015873},"CST/123/1/S05/S06":{"image_mapr":0.9886666665758403,"image_rank1":0.9936507936507936,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9936507936507936,"rank1_single_query_individual_gallery":0.9936507936507936},"CST/123/1/S05/S07":{"image_mapr":0.9326031746183122,"image_rank1":0.9555555555555556,"mean_score_rank1":0.9682539682539683,"rank1_five_query_centroid_gallery":0.9682539682539683,"rank1_five_query_individual_gallery":0.9682539682539683,"rank1_single_query_centroid_gallery":0.9523809523809524,"rank1_single_query_individual_gallery":0.9555555555555556},"CST/123/1/S06/S07":{"image_mapr":0.995375661395845,"image_rank1":0.9936507936507936,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9968253968253968,"rank1_single_query_individual_gallery":0.9936507936507936},"CST/123/2/S04/S05":{"image_mapr":0.9794838708446872,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/123/2/S04/S06":{"image_mapr":0.8272580646795611,"image_rank1":0.8806451612903226,"mean_score_rank1":0.9516129032258064,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.9516129032258064,"rank1_single_query_centroid_gallery":0.9032258064516128,"rank1_single_query_individual_gallery":0.8806451612903226},"CST/123/2/S04/S07":{"image_mapr":0.7061075265945927,"image_rank1":0.7903225806451613,"mean_score_rank1":0.8387096774193549,"rank1_five_query_centroid_gallery":0.8387096774193549,"rank1_five_query_individual_gallery":0.8548387096774194,"rank1_single_query_centroid_gallery":0.8225806451612904,"rank1_single_query_individual_gallery":0.7903225806451613},"CST/123/2/S05/S06":{"image_mapr":0.9662150537583136,"image_rank1":0.9741935483870968,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9741935483870968,"rank1_single_query_individual_gallery":0.9741935483870968},"CST/123/2/S05/S07":{"image_mapr":0.8993548387865867,"image_rank1":0.9258064516129032,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9193548387096775,"rank1_single_query_individual_gallery":0.9258064516129032},"CST/123/2/S06/S07":{"image_mapr":1.0,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/123/3/S04/S05":{"image_mapr":0.987978494551874,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/123/3/S04/S06":{"image_mapr":0.8403978487753098,"image_rank1":0.9225806451612903,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9516129032258064,"rank1_single_query_centroid_gallery":0.9129032258064516,"rank1_single_query_individual_gallery":0.9225806451612903},"CST/123/3/S04/S07":{"image_mapr":0.6817849461205543,"image_rank1":0.7741935483870968,"mean_score_rank1":0.8225806451612904,"rank1_five_query_centroid_gallery":0.8225806451612904,"rank1_five_query_individual_gallery":0.7903225806451613,"rank1_single_query_centroid_gallery":0.7903225806451613,"rank1_single_query_individual_gallery":0.7741935483870968},"CST/123/3/S05/S06":{"image_mapr":0.9815053763504947,"image_rank1":0.9903225806451611,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9903225806451611,"rank1_single_query_individual_gallery":0.9903225806451611},"CST/123/3/S05/S07":{"image_mapr":0.9604193547464186,"image_rank1":0.9774193548387096,"mean_score_rank1":0.9838709677419356,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9838709677419356,"rank1_single_query_individual_gallery":0.9774193548387096},"CST/123/3/S06/S07":{"image_mapr":0.9851612903225806,"image_rank1":0.9903225806451611,"mean_score_rank1":0.9838709677419356,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9870967741935485,"rank1_single_query_individual_gallery":0.9903225806451611},"CST/123/4/S04/S05":{"image_mapr":0.991290322580645,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/123/4/S04/S06":{"image_mapr":0.8247849462301501,"image_rank1":0.867741935483871,"mean_score_rank1":0.9032258064516128,"rank1_five_query_centroid_gallery":0.9032258064516128,"rank1_five_query_individual_gallery":0.9032258064516128,"rank1_single_query_centroid_gallery":0.864516129032258,"rank1_single_query_individual_gallery":0.867741935483871},"CST/123/4/S04/S07":{"image_mapr":0.6985053764908545,"image_rank1":0.7677419354838709,"mean_score_rank1":0.7741935483870968,"rank1_five_query_centroid_gallery":0.7741935483870968,"rank1_five_query_individual_gallery":0.7741935483870968,"rank1_single_query_centroid_gallery":0.7612903225806451,"rank1_single_query_individual_gallery":0.7677419354838709},"CST/123/4/S05/S06":{"image_mapr":0.9879677418739565,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":1.0},"CST/123/4/S05/S07":{"image_mapr":0.9436989247125964,"image_rank1":0.9580645161290322,"mean_score_rank1":0.9838709677419356,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9645161290322579,"rank1_single_query_individual_gallery":0.9580645161290322},"CST/123/4/S06/S07":{"image_mapr":0.9987096774193547,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/123/5/S04/S05":{"image_mapr":0.9863225806143976,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/123/5/S04/S06":{"image_mapr":0.840978494401901,"image_rank1":0.9096774193548388,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9516129032258064,"rank1_single_query_centroid_gallery":0.9161290322580643,"rank1_single_query_individual_gallery":0.9096774193548388},"CST/123/5/S04/S07":{"image_mapr":0.7094193545368409,"image_rank1":0.8096774193548387,"mean_score_rank1":0.8387096774193549,"rank1_five_query_centroid_gallery":0.8387096774193549,"rank1_five_query_individual_gallery":0.8387096774193549,"rank1_single_query_centroid_gallery":0.8,"rank1_single_query_individual_gallery":0.8096774193548387},"CST/123/5/S05/S06":{"image_mapr":0.9940645160982684,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/123/5/S05/S07":{"image_mapr":0.9236559140489947,"image_rank1":0.9354838709677421,"mean_score_rank1":0.9516129032258064,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.9516129032258064,"rank1_single_query_centroid_gallery":0.9387096774193547,"rank1_single_query_individual_gallery":0.9354838709677421},"CST/123/5/S06/S07":{"image_mapr":0.9972473118382116,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/2026/1/S04/S05":{"image_mapr":0.9921269840664334,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/2026/1/S04/S06":{"image_mapr":0.9483915343927959,"image_rank1":0.9746031746031746,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9873015873015872,"rank1_single_query_individual_gallery":0.9746031746031746},"CST/2026/1/S04/S07":{"image_mapr":0.8200952381179447,"image_rank1":0.9079365079365079,"mean_score_rank1":0.9365079365079364,"rank1_five_query_centroid_gallery":0.9365079365079364,"rank1_five_query_individual_gallery":0.9206349206349206,"rank1_single_query_centroid_gallery":0.9079365079365079,"rank1_single_query_individual_gallery":0.9079365079365079},"CST/2026/1/S05/S06":{"image_mapr":0.9826031745426238,"image_rank1":0.9873015873015872,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":0.9841269841269841,"rank1_single_query_centroid_gallery":0.9873015873015872,"rank1_single_query_individual_gallery":0.9873015873015872},"CST/2026/1/S05/S07":{"image_mapr":0.9518412698261323,"image_rank1":0.9714285714285714,"mean_score_rank1":0.9841269841269841,"rank1_five_query_centroid_gallery":0.9841269841269841,"rank1_five_query_individual_gallery":0.9841269841269841,"rank1_single_query_centroid_gallery":0.961904761904762,"rank1_single_query_individual_gallery":0.9714285714285714},"CST/2026/1/S06/S07":{"image_mapr":0.9936507936507936,"image_rank1":0.9936507936507936,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9936507936507936,"rank1_single_query_individual_gallery":0.9936507936507936},"CST/2026/2/S04/S05":{"image_mapr":0.9742473116805477,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/2026/2/S04/S06":{"image_mapr":0.8929569890999025,"image_rank1":0.9451612903225807,"mean_score_rank1":0.9516129032258064,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9483870967741936,"rank1_single_query_individual_gallery":0.9451612903225807},"CST/2026/2/S04/S07":{"image_mapr":0.7483440860144553,"image_rank1":0.8096774193548387,"mean_score_rank1":0.9032258064516128,"rank1_five_query_centroid_gallery":0.9032258064516128,"rank1_five_query_individual_gallery":0.8709677419354839,"rank1_single_query_centroid_gallery":0.8419354838709677,"rank1_single_query_individual_gallery":0.8096774193548387},"CST/2026/2/S05/S06":{"image_mapr":0.9683118279999304,"image_rank1":0.9838709677419356,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9903225806451611,"rank1_single_query_individual_gallery":0.9838709677419356},"CST/2026/2/S05/S07":{"image_mapr":0.9315591397593096,"image_rank1":0.9612903225806453,"mean_score_rank1":0.9838709677419356,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9580645161290322,"rank1_single_query_individual_gallery":0.9612903225806453},"CST/2026/2/S06/S07":{"image_mapr":1.0,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/2026/3/S04/S05":{"image_mapr":0.9847419354223436,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/2026/3/S04/S06":{"image_mapr":0.875860214935195,"image_rank1":0.9387096774193547,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9354838709677421,"rank1_single_query_individual_gallery":0.9387096774193547},"CST/2026/3/S04/S07":{"image_mapr":0.7390645156175857,"image_rank1":0.8387096774193549,"mean_score_rank1":0.8548387096774194,"rank1_five_query_centroid_gallery":0.8548387096774194,"rank1_five_query_individual_gallery":0.8548387096774194,"rank1_single_query_centroid_gallery":0.8322580645161292,"rank1_single_query_individual_gallery":0.8387096774193549},"CST/2026/3/S05/S06":{"image_mapr":0.9763225806143976,"image_rank1":0.9838709677419356,"mean_score_rank1":0.9838709677419356,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9838709677419356,"rank1_single_query_individual_gallery":0.9838709677419356},"CST/2026/3/S05/S07":{"image_mapr":0.9311935482486602,"image_rank1":0.9548387096774194,"mean_score_rank1":0.967741935483871,"rank1_five_query_centroid_gallery":0.967741935483871,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9548387096774194,"rank1_single_query_individual_gallery":0.9548387096774194},"CST/2026/3/S06/S07":{"image_mapr":0.983709677419355,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9903225806451611,"rank1_single_query_individual_gallery":0.9935483870967743},"CST/2026/4/S04/S05":{"image_mapr":0.9925591398054556,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/2026/4/S04/S06":{"image_mapr":0.8774086018243143,"image_rank1":0.9225806451612903,"mean_score_rank1":0.9516129032258064,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.9516129032258064,"rank1_single_query_centroid_gallery":0.9225806451612903,"rank1_single_query_individual_gallery":0.9225806451612903},"CST/2026/4/S04/S07":{"image_mapr":0.7533225805913248,"image_rank1":0.8258064516129032,"mean_score_rank1":0.8387096774193549,"rank1_five_query_centroid_gallery":0.8387096774193549,"rank1_five_query_individual_gallery":0.8225806451612904,"rank1_single_query_centroid_gallery":0.8354838709677419,"rank1_single_query_individual_gallery":0.8258064516129032},"CST/2026/4/S05/S06":{"image_mapr":0.9654516128282392,"image_rank1":0.9838709677419356,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9806451612903225,"rank1_single_query_individual_gallery":0.9838709677419356},"CST/2026/4/S05/S07":{"image_mapr":0.9139032258141424,"image_rank1":0.9387096774193547,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9483870967741936,"rank1_single_query_individual_gallery":0.9387096774193547},"CST/2026/4/S06/S07":{"image_mapr":1.0,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/2026/5/S04/S05":{"image_mapr":0.9874838709062146,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/2026/5/S04/S06":{"image_mapr":0.8409462362816258,"image_rank1":0.9064516129032261,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9161290322580643,"rank1_single_query_individual_gallery":0.9064516129032261},"CST/2026/5/S04/S07":{"image_mapr":0.7307741930888545,"image_rank1":0.8354838709677419,"mean_score_rank1":0.9193548387096775,"rank1_five_query_centroid_gallery":0.9193548387096775,"rank1_five_query_individual_gallery":0.9193548387096775,"rank1_single_query_centroid_gallery":0.8516129032258064,"rank1_single_query_individual_gallery":0.8354838709677419},"CST/2026/5/S05/S06":{"image_mapr":0.9885053762889676,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9935483870967743,"rank1_single_query_individual_gallery":0.9935483870967743},"CST/2026/5/S05/S07":{"image_mapr":0.9283333334903564,"image_rank1":0.9451612903225807,"mean_score_rank1":0.9516129032258064,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9483870967741936,"rank1_single_query_individual_gallery":0.9451612903225807},"CST/2026/5/S06/S07":{"image_mapr":1.0,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/42/1/S04/S05":{"image_mapr":0.9932275132338204,"image_rank1":0.9968253968253968,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9968253968253968,"rank1_single_query_individual_gallery":0.9968253968253968},"CST/42/1/S04/S06":{"image_mapr":0.909417988951244,"image_rank1":0.9682539682539683,"mean_score_rank1":0.9682539682539683,"rank1_five_query_centroid_gallery":0.9682539682539683,"rank1_five_query_individual_gallery":0.9682539682539683,"rank1_single_query_centroid_gallery":0.9587301587301588,"rank1_single_query_individual_gallery":0.9682539682539683},"CST/42/1/S04/S07":{"image_mapr":0.8036507931493578,"image_rank1":0.8857142857142857,"mean_score_rank1":0.9047619047619048,"rank1_five_query_centroid_gallery":0.9047619047619048,"rank1_five_query_individual_gallery":0.9047619047619048,"rank1_single_query_centroid_gallery":0.8698412698412699,"rank1_single_query_individual_gallery":0.8857142857142857},"CST/42/1/S05/S06":{"image_mapr":0.9789523808918302,"image_rank1":0.9904761904761904,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9841269841269841,"rank1_single_query_individual_gallery":0.9904761904761904},"CST/42/1/S05/S07":{"image_mapr":0.9192275131411024,"image_rank1":0.9555555555555556,"mean_score_rank1":0.9841269841269841,"rank1_five_query_centroid_gallery":0.9841269841269841,"rank1_five_query_individual_gallery":0.9682539682539683,"rank1_single_query_centroid_gallery":0.9523809523809524,"rank1_single_query_individual_gallery":0.9555555555555556},"CST/42/1/S06/S07":{"image_mapr":0.9961904761904762,"image_rank1":0.9968253968253968,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9968253968253968,"rank1_single_query_individual_gallery":0.9968253968253968},"CST/42/2/S04/S05":{"image_mapr":0.9644193547771822,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9935483870967743},"CST/42/2/S04/S06":{"image_mapr":0.8511290321138596,"image_rank1":0.9225806451612903,"mean_score_rank1":0.967741935483871,"rank1_five_query_centroid_gallery":0.967741935483871,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9258064516129032,"rank1_single_query_individual_gallery":0.9225806451612903},"CST/42/2/S04/S07":{"image_mapr":0.7453548385731635,"image_rank1":0.8516129032258064,"mean_score_rank1":0.9032258064516128,"rank1_five_query_centroid_gallery":0.9032258064516128,"rank1_five_query_individual_gallery":0.8870967741935484,"rank1_single_query_centroid_gallery":0.8258064516129032,"rank1_single_query_individual_gallery":0.8516129032258064},"CST/42/2/S05/S06":{"image_mapr":0.9793978492675286,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9935483870967743,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/42/2/S05/S07":{"image_mapr":0.9331935482159736,"image_rank1":0.9580645161290322,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9580645161290322,"rank1_single_query_individual_gallery":0.9580645161290322},"CST/42/2/S06/S07":{"image_mapr":0.9993548387096775,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/42/3/S04/S05":{"image_mapr":0.9868387096158919,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/42/3/S04/S06":{"image_mapr":0.881935483813286,"image_rank1":0.9161290322580643,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9193548387096775,"rank1_single_query_centroid_gallery":0.9322580645161289,"rank1_single_query_individual_gallery":0.9161290322580643},"CST/42/3/S04/S07":{"image_mapr":0.7528172040274067,"image_rank1":0.8225806451612904,"mean_score_rank1":0.8387096774193549,"rank1_five_query_centroid_gallery":0.8387096774193549,"rank1_five_query_individual_gallery":0.8387096774193549,"rank1_single_query_centroid_gallery":0.8193548387096774,"rank1_single_query_individual_gallery":0.8225806451612904},"CST/42/3/S05/S06":{"image_mapr":0.9781720430620255,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9903225806451611,"rank1_single_query_individual_gallery":0.9935483870967743},"CST/42/3/S05/S07":{"image_mapr":0.9430860212349124,"image_rank1":0.9774193548387096,"mean_score_rank1":0.9838709677419356,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.967741935483871,"rank1_single_query_individual_gallery":0.9774193548387096},"CST/42/3/S06/S07":{"image_mapr":0.9914838709369783,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9935483870967743,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/42/4/S04/S05":{"image_mapr":0.9891612902764351,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/42/4/S04/S06":{"image_mapr":0.8594516122725703,"image_rank1":0.9193548387096775,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9129032258064516,"rank1_single_query_individual_gallery":0.9193548387096775},"CST/42/4/S04/S07":{"image_mapr":0.7723870961896835,"image_rank1":0.8548387096774194,"mean_score_rank1":0.8548387096774194,"rank1_five_query_centroid_gallery":0.8548387096774194,"rank1_five_query_individual_gallery":0.8548387096774194,"rank1_single_query_centroid_gallery":0.8419354838709677,"rank1_single_query_individual_gallery":0.8548387096774194},"CST/42/4/S05/S06":{"image_mapr":0.979473118320588,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9935483870967743,"rank1_single_query_individual_gallery":0.9935483870967743},"CST/42/4/S05/S07":{"image_mapr":0.9439784944922693,"image_rank1":0.9774193548387096,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9806451612903225,"rank1_single_query_individual_gallery":0.9774193548387096},"CST/42/4/S06/S07":{"image_mapr":0.9980645161290321,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"CST/42/5/S04/S05":{"image_mapr":0.9822688171940465,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":0.9967741935483871},"CST/42/5/S04/S06":{"image_mapr":0.8699784943653691,"image_rank1":0.9516129032258064,"mean_score_rank1":0.9516129032258064,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9258064516129032,"rank1_single_query_individual_gallery":0.9516129032258064},"CST/42/5/S04/S07":{"image_mapr":0.7262473116959295,"image_rank1":0.8387096774193549,"mean_score_rank1":0.8548387096774194,"rank1_five_query_centroid_gallery":0.8548387096774194,"rank1_five_query_individual_gallery":0.8870967741935484,"rank1_single_query_centroid_gallery":0.8483870967741935,"rank1_single_query_individual_gallery":0.8387096774193549},"CST/42/5/S05/S06":{"image_mapr":0.9805161289726534,"image_rank1":0.9838709677419356,"mean_score_rank1":0.9838709677419356,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9838709677419356,"rank1_single_query_individual_gallery":0.9838709677419356},"CST/42/5/S05/S07":{"image_mapr":0.9085483869717967,"image_rank1":0.9290322580645162,"mean_score_rank1":0.9354838709677421,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9322580645161289,"rank1_single_query_individual_gallery":0.9290322580645162},"CST/42/5/S06/S07":{"image_mapr":0.9993548387096775,"image_rank1":1.0,"mean_score_rank1":1.0,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/123/1/S04/S05":{"image_mapr":0.981809523748973,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3119054359103006,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/123/1/S04/S06":{"image_mapr":0.8605291002988816,"image_rank1":0.9142857142857145,"mean_score_rank1":0.9523809523809524,"mean_true_vs_impostor_margin":0.16863124578718156,"rank1_five_query_centroid_gallery":0.9523809523809524,"rank1_five_query_individual_gallery":0.9206349206349206,"rank1_single_query_centroid_gallery":0.93015873015873,"rank1_single_query_individual_gallery":0.9142857142857145},"PST/123/1/S04/S07":{"image_mapr":0.7571640214465915,"image_rank1":0.8158730158730159,"mean_score_rank1":0.8571428571428571,"mean_true_vs_impostor_margin":0.11014240038773371,"rank1_five_query_centroid_gallery":0.8571428571428571,"rank1_five_query_individual_gallery":0.8571428571428571,"rank1_single_query_centroid_gallery":0.8285714285714286,"rank1_single_query_individual_gallery":0.8158730158730159},"PST/123/1/S05/S06":{"image_mapr":0.9652486770872086,"image_rank1":0.9873015873015872,"mean_score_rank1":0.9841269841269841,"mean_true_vs_impostor_margin":0.2603987783193588,"rank1_five_query_centroid_gallery":0.9841269841269841,"rank1_five_query_individual_gallery":0.9841269841269841,"rank1_single_query_centroid_gallery":0.9873015873015872,"rank1_single_query_individual_gallery":0.9873015873015872},"PST/123/1/S05/S07":{"image_mapr":0.8643386243165484,"image_rank1":0.9523809523809524,"mean_score_rank1":0.9682539682539683,"mean_true_vs_impostor_margin":0.18422689972415804,"rank1_five_query_centroid_gallery":0.9682539682539683,"rank1_five_query_individual_gallery":0.9841269841269841,"rank1_single_query_centroid_gallery":0.9269841269841269,"rank1_single_query_individual_gallery":0.9523809523809524},"PST/123/1/S06/S07":{"image_mapr":0.9936507936224106,"image_rank1":0.9968253968253968,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.36387623217370774,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9968253968253968,"rank1_single_query_individual_gallery":0.9968253968253968},"PST/123/2/S04/S05":{"image_mapr":0.9603440860009964,"image_rank1":0.9838709677419356,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.2727029001520526,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9903225806451611,"rank1_single_query_individual_gallery":0.9838709677419356},"PST/123/2/S04/S06":{"image_mapr":0.7598709675861943,"image_rank1":0.8516129032258064,"mean_score_rank1":0.8709677419354839,"mean_true_vs_impostor_margin":0.12407290892254921,"rank1_five_query_centroid_gallery":0.8709677419354839,"rank1_five_query_individual_gallery":0.8548387096774194,"rank1_single_query_centroid_gallery":0.8483870967741935,"rank1_single_query_individual_gallery":0.8516129032258064},"PST/123/2/S04/S07":{"image_mapr":0.6064086023742152,"image_rank1":0.7258064516129032,"mean_score_rank1":0.7258064516129032,"mean_true_vs_impostor_margin":0.06727946208369347,"rank1_five_query_centroid_gallery":0.7258064516129032,"rank1_five_query_individual_gallery":0.7258064516129032,"rank1_single_query_centroid_gallery":0.7064516129032258,"rank1_single_query_individual_gallery":0.7258064516129032},"PST/123/2/S05/S06":{"image_mapr":0.9324408600887943,"image_rank1":0.9645161290322579,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.23644290330909914,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9645161290322579,"rank1_single_query_individual_gallery":0.9645161290322579},"PST/123/2/S05/S07":{"image_mapr":0.8639677417086018,"image_rank1":0.9096774193548388,"mean_score_rank1":0.9354838709677421,"mean_true_vs_impostor_margin":0.1667792891783099,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9,"rank1_single_query_individual_gallery":0.9096774193548388},"PST/123/2/S06/S07":{"image_mapr":0.995172043000498,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3462806358933449,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":0.9967741935483871},"PST/123/3/S04/S05":{"image_mapr":0.9851612903225806,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.32300391192397765,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9967741935483871},"PST/123/3/S04/S06":{"image_mapr":0.854688171955847,"image_rank1":0.9258064516129032,"mean_score_rank1":0.9354838709677421,"mean_true_vs_impostor_margin":0.15031587183475495,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9193548387096775,"rank1_single_query_centroid_gallery":0.9161290322580643,"rank1_single_query_individual_gallery":0.9258064516129032},"PST/123/3/S04/S07":{"image_mapr":0.6883333332596286,"image_rank1":0.7838709677419353,"mean_score_rank1":0.7903225806451613,"mean_true_vs_impostor_margin":0.0972216980591897,"rank1_five_query_centroid_gallery":0.7903225806451613,"rank1_five_query_individual_gallery":0.8064516129032258,"rank1_single_query_centroid_gallery":0.7741935483870968,"rank1_single_query_individual_gallery":0.7838709677419353},"PST/123/3/S05/S06":{"image_mapr":0.960344085952928,"image_rank1":0.9806451612903225,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.25951568599670166,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9774193548387096,"rank1_single_query_individual_gallery":0.9806451612903225},"PST/123/3/S05/S07":{"image_mapr":0.8815698923314773,"image_rank1":0.9290322580645162,"mean_score_rank1":0.9516129032258064,"mean_true_vs_impostor_margin":0.17171301327405436,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9258064516129032,"rank1_single_query_individual_gallery":0.9290322580645162},"PST/123/3/S06/S07":{"image_mapr":0.9797741935330052,"image_rank1":0.9838709677419356,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.33370631664030015,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9870967741935485,"rank1_single_query_individual_gallery":0.9838709677419356},"PST/123/4/S04/S05":{"image_mapr":0.9865161289707306,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.31418477181465393,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9967741935483871},"PST/123/4/S04/S06":{"image_mapr":0.79779569882539,"image_rank1":0.864516129032258,"mean_score_rank1":0.9032258064516128,"mean_true_vs_impostor_margin":0.14290701222996557,"rank1_five_query_centroid_gallery":0.9032258064516128,"rank1_five_query_individual_gallery":0.9032258064516128,"rank1_single_query_centroid_gallery":0.8741935483870968,"rank1_single_query_individual_gallery":0.864516129032258},"PST/123/4/S04/S07":{"image_mapr":0.6543118281422121,"image_rank1":0.7322580645161291,"mean_score_rank1":0.7580645161290324,"mean_true_vs_impostor_margin":0.0839688986059158,"rank1_five_query_centroid_gallery":0.7580645161290324,"rank1_five_query_individual_gallery":0.7258064516129032,"rank1_single_query_centroid_gallery":0.7483870967741936,"rank1_single_query_individual_gallery":0.7322580645161291},"PST/123/4/S05/S06":{"image_mapr":0.9640967741704756,"image_rank1":0.9870967741935485,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.24420849233865738,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9806451612903225,"rank1_single_query_individual_gallery":0.9870967741935485},"PST/123/4/S05/S07":{"image_mapr":0.9033870966684434,"image_rank1":0.9548387096774194,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.185642904475812,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9612903225806453,"rank1_single_query_individual_gallery":0.9548387096774194},"PST/123/4/S06/S07":{"image_mapr":0.9879677418739565,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3635209829576554,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9935483870967743},"PST/123/5/S04/S05":{"image_mapr":0.9518172042600568,"image_rank1":0.9870967741935485,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.2756709153133054,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9870967741935485,"rank1_single_query_individual_gallery":0.9870967741935485},"PST/123/5/S04/S06":{"image_mapr":0.7890645161751777,"image_rank1":0.864516129032258,"mean_score_rank1":0.9193548387096775,"mean_true_vs_impostor_margin":0.1246370360735924,"rank1_five_query_centroid_gallery":0.9193548387096775,"rank1_five_query_individual_gallery":0.8870967741935484,"rank1_single_query_centroid_gallery":0.867741935483871,"rank1_single_query_individual_gallery":0.864516129032258},"PST/123/5/S04/S07":{"image_mapr":0.5735698924045409,"image_rank1":0.6903225806451613,"mean_score_rank1":0.7419354838709676,"mean_true_vs_impostor_margin":0.05786916579931013,"rank1_five_query_centroid_gallery":0.7419354838709676,"rank1_five_query_individual_gallery":0.7580645161290324,"rank1_single_query_centroid_gallery":0.7161290322580647,"rank1_single_query_individual_gallery":0.6903225806451613},"PST/123/5/S05/S06":{"image_mapr":0.9431505375331448,"image_rank1":0.9709677419354839,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.23638582941024533,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9709677419354839,"rank1_single_query_individual_gallery":0.9709677419354839},"PST/123/5/S05/S07":{"image_mapr":0.8654623653427248,"image_rank1":0.9225806451612903,"mean_score_rank1":0.9516129032258064,"mean_true_vs_impostor_margin":0.15548938387824643,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.9516129032258064,"rank1_single_query_centroid_gallery":0.9225806451612903,"rank1_single_query_individual_gallery":0.9225806451612903},"PST/123/5/S06/S07":{"image_mapr":0.9942580644546019,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3605927372171033,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":1.0},"PST/2026/1/S04/S05":{"image_mapr":0.9791111110505603,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.31298855836429296,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/2026/1/S04/S06":{"image_mapr":0.8815873014075416,"image_rank1":0.9460317460317459,"mean_score_rank1":0.9523809523809524,"mean_true_vs_impostor_margin":0.1732736097914832,"rank1_five_query_centroid_gallery":0.9523809523809524,"rank1_five_query_individual_gallery":0.9523809523809524,"rank1_single_query_centroid_gallery":0.9365079365079364,"rank1_single_query_individual_gallery":0.9460317460317459},"PST/2026/1/S04/S07":{"image_mapr":0.7671746029172624,"image_rank1":0.8285714285714286,"mean_score_rank1":0.873015873015873,"mean_true_vs_impostor_margin":0.1097335873615174,"rank1_five_query_centroid_gallery":0.873015873015873,"rank1_five_query_individual_gallery":0.8571428571428571,"rank1_single_query_centroid_gallery":0.8380952380952381,"rank1_single_query_individual_gallery":0.8285714285714286},"PST/2026/1/S05/S06":{"image_mapr":0.9644761902661553,"image_rank1":0.9809523809523807,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.2533480751609045,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9809523809523807,"rank1_single_query_individual_gallery":0.9809523809523807},"PST/2026/1/S05/S07":{"image_mapr":0.8586560844145125,"image_rank1":0.9238095238095237,"mean_score_rank1":0.9206349206349206,"mean_true_vs_impostor_margin":0.1643754191814907,"rank1_five_query_centroid_gallery":0.9206349206349206,"rank1_five_query_individual_gallery":0.9523809523809524,"rank1_single_query_centroid_gallery":0.9079365079365079,"rank1_single_query_individual_gallery":0.9238095238095237},"PST/2026/1/S06/S07":{"image_mapr":0.9927195766993933,"image_rank1":0.9968253968253968,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3616213522733204,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9936507936507936,"rank1_single_query_individual_gallery":0.9968253968253968},"PST/2026/2/S04/S05":{"image_mapr":0.9489784945211102,"image_rank1":0.9870967741935485,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.24496858773692962,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9870967741935485,"rank1_single_query_individual_gallery":0.9870967741935485},"PST/2026/2/S04/S06":{"image_mapr":0.7050107522933715,"image_rank1":0.7935483870967742,"mean_score_rank1":0.8064516129032258,"mean_true_vs_impostor_margin":0.09707555246929969,"rank1_five_query_centroid_gallery":0.8064516129032258,"rank1_five_query_individual_gallery":0.8225806451612904,"rank1_single_query_centroid_gallery":0.7838709677419353,"rank1_single_query_individual_gallery":0.7935483870967742},"PST/2026/2/S04/S07":{"image_mapr":0.564505376229363,"image_rank1":0.6419354838709679,"mean_score_rank1":0.6774193548387096,"mean_true_vs_impostor_margin":0.04991698308337119,"rank1_five_query_centroid_gallery":0.6774193548387096,"rank1_five_query_individual_gallery":0.6451612903225806,"rank1_single_query_centroid_gallery":0.670967741935484,"rank1_single_query_individual_gallery":0.6419354838709679},"PST/2026/2/S05/S06":{"image_mapr":0.9626451611999542,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.2498674778207656,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9870967741935485,"rank1_single_query_individual_gallery":0.9935483870967743},"PST/2026/2/S05/S07":{"image_mapr":0.8949892470529001,"image_rank1":0.9483870967741936,"mean_score_rank1":0.9516129032258064,"mean_true_vs_impostor_margin":0.17430198947268147,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9483870967741936,"rank1_single_query_individual_gallery":0.9483870967741936},"PST/2026/2/S06/S07":{"image_mapr":0.9958387096466557,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.33960078435559427,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/2026/3/S04/S05":{"image_mapr":0.983612903164279,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3060475100432673,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9967741935483871,"rank1_single_query_individual_gallery":0.9967741935483871},"PST/2026/3/S04/S06":{"image_mapr":0.802591397531571,"image_rank1":0.8903225806451612,"mean_score_rank1":0.9032258064516128,"mean_true_vs_impostor_margin":0.13594924110558726,"rank1_five_query_centroid_gallery":0.9032258064516128,"rank1_five_query_individual_gallery":0.9193548387096775,"rank1_single_query_centroid_gallery":0.8774193548387097,"rank1_single_query_individual_gallery":0.8903225806451612},"PST/2026/3/S04/S07":{"image_mapr":0.6868602147313855,"image_rank1":0.8,"mean_score_rank1":0.8225806451612904,"mean_true_vs_impostor_margin":0.09066300329662139,"rank1_five_query_centroid_gallery":0.8225806451612904,"rank1_five_query_individual_gallery":0.8548387096774194,"rank1_single_query_centroid_gallery":0.7870967741935485,"rank1_single_query_individual_gallery":0.8},"PST/2026/3/S05/S06":{"image_mapr":0.9751827956591884,"image_rank1":0.9903225806451611,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.27396536594437015,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9935483870967743,"rank1_single_query_individual_gallery":0.9903225806451611},"PST/2026/3/S05/S07":{"image_mapr":0.8831720432831395,"image_rank1":0.9322580645161289,"mean_score_rank1":0.967741935483871,"mean_true_vs_impostor_margin":0.17730879038572311,"rank1_five_query_centroid_gallery":0.967741935483871,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9290322580645162,"rank1_single_query_individual_gallery":0.9322580645161289},"PST/2026/3/S06/S07":{"image_mapr":0.9869032258083744,"image_rank1":0.9903225806451611,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.34540924521223193,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9870967741935485,"rank1_single_query_individual_gallery":0.9903225806451611},"PST/2026/4/S04/S05":{"image_mapr":0.9712903225037359,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.2865573863829336,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9935483870967743,"rank1_single_query_individual_gallery":0.9935483870967743},"PST/2026/4/S04/S06":{"image_mapr":0.7868817203179481,"image_rank1":0.864516129032258,"mean_score_rank1":0.9032258064516128,"mean_true_vs_impostor_margin":0.1383142214628958,"rank1_five_query_centroid_gallery":0.9032258064516128,"rank1_five_query_individual_gallery":0.9193548387096775,"rank1_single_query_centroid_gallery":0.8774193548387097,"rank1_single_query_individual_gallery":0.864516129032258},"PST/2026/4/S04/S07":{"image_mapr":0.661387096614607,"image_rank1":0.7774193548387097,"mean_score_rank1":0.8064516129032258,"mean_true_vs_impostor_margin":0.09651845395565033,"rank1_five_query_centroid_gallery":0.8064516129032258,"rank1_five_query_individual_gallery":0.8064516129032258,"rank1_single_query_centroid_gallery":0.7483870967741936,"rank1_single_query_individual_gallery":0.7774193548387097},"PST/2026/4/S05/S06":{"image_mapr":0.9679677418451156,"image_rank1":0.9903225806451611,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.23768490129901518,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9903225806451611,"rank1_single_query_individual_gallery":0.9903225806451611},"PST/2026/4/S05/S07":{"image_mapr":0.9085591397073961,"image_rank1":0.9548387096774194,"mean_score_rank1":0.967741935483871,"mean_true_vs_impostor_margin":0.17652335513022638,"rank1_five_query_centroid_gallery":0.967741935483871,"rank1_five_query_individual_gallery":0.9516129032258064,"rank1_single_query_centroid_gallery":0.9548387096774194,"rank1_single_query_individual_gallery":0.9548387096774194},"PST/2026/4/S06/S07":{"image_mapr":0.9961290322580646,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3568021900711521,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/2026/5/S04/S05":{"image_mapr":0.9581075268407022,"image_rank1":0.9806451612903225,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.28706738819037714,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9806451612903225,"rank1_single_query_individual_gallery":0.9806451612903225},"PST/2026/5/S04/S06":{"image_mapr":0.763580645620823,"image_rank1":0.8451612903225807,"mean_score_rank1":0.9193548387096775,"mean_true_vs_impostor_margin":0.13114546763320123,"rank1_five_query_centroid_gallery":0.9193548387096775,"rank1_five_query_individual_gallery":0.9032258064516128,"rank1_single_query_centroid_gallery":0.8709677419354839,"rank1_single_query_individual_gallery":0.8451612903225807},"PST/2026/5/S04/S07":{"image_mapr":0.6074516128243937,"image_rank1":0.7387096774193549,"mean_score_rank1":0.7580645161290324,"mean_true_vs_impostor_margin":0.07776650315330874,"rank1_five_query_centroid_gallery":0.7580645161290324,"rank1_five_query_individual_gallery":0.7741935483870968,"rank1_single_query_centroid_gallery":0.7419354838709676,"rank1_single_query_individual_gallery":0.7387096774193549},"PST/2026/5/S05/S06":{"image_mapr":0.9549999998942498,"image_rank1":0.9870967741935485,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.2541043334430264,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9806451612903225,"rank1_single_query_individual_gallery":0.9870967741935485},"PST/2026/5/S05/S07":{"image_mapr":0.8717956990003586,"image_rank1":0.9129032258064516,"mean_score_rank1":0.9354838709677421,"mean_true_vs_impostor_margin":0.1761792859723491,"rank1_five_query_centroid_gallery":0.9354838709677421,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9193548387096775,"rank1_single_query_individual_gallery":0.9129032258064516},"PST/2026/5/S06/S07":{"image_mapr":0.9928387096620377,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3697843188720365,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/42/1/S04/S05":{"image_mapr":0.9777142856234596,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3033182522607228,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9968253968253968,"rank1_single_query_individual_gallery":1.0},"PST/42/1/S04/S06":{"image_mapr":0.8221693120778553,"image_rank1":0.8920634920634921,"mean_score_rank1":0.9365079365079364,"mean_true_vs_impostor_margin":0.1561986863140076,"rank1_five_query_centroid_gallery":0.9365079365079364,"rank1_five_query_individual_gallery":0.9206349206349206,"rank1_single_query_centroid_gallery":0.9015873015873016,"rank1_single_query_individual_gallery":0.8920634920634921},"PST/42/1/S04/S07":{"image_mapr":0.678687830415983,"image_rank1":0.7523809523809524,"mean_score_rank1":0.8095238095238095,"mean_true_vs_impostor_margin":0.09221425652503967,"rank1_five_query_centroid_gallery":0.8095238095238095,"rank1_five_query_individual_gallery":0.7619047619047619,"rank1_single_query_centroid_gallery":0.7682539682539684,"rank1_single_query_individual_gallery":0.7523809523809524},"PST/42/1/S05/S06":{"image_mapr":0.9474814813856096,"image_rank1":0.9904761904761904,"mean_score_rank1":0.9841269841269841,"mean_true_vs_impostor_margin":0.2482998720237187,"rank1_five_query_centroid_gallery":0.9841269841269841,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9777777777777775,"rank1_single_query_individual_gallery":0.9904761904761904},"PST/42/1/S05/S07":{"image_mapr":0.8172486770436876,"image_rank1":0.9174603174603176,"mean_score_rank1":0.9365079365079364,"mean_true_vs_impostor_margin":0.17076896296607125,"rank1_five_query_centroid_gallery":0.9365079365079364,"rank1_five_query_individual_gallery":0.9523809523809524,"rank1_single_query_centroid_gallery":0.9079365079365079,"rank1_single_query_individual_gallery":0.9174603174603176},"PST/42/1/S06/S07":{"image_mapr":0.9916190475887724,"image_rank1":0.9936507936507936,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3572331666946411,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9936507936507936,"rank1_single_query_individual_gallery":0.9936507936507936},"PST/42/2/S04/S05":{"image_mapr":0.9589784945211105,"image_rank1":0.9870967741935485,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.27770969012091234,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9774193548387096,"rank1_single_query_individual_gallery":0.9870967741935485},"PST/42/2/S04/S06":{"image_mapr":0.7747096774078185,"image_rank1":0.8709677419354839,"mean_score_rank1":0.8709677419354839,"mean_true_vs_impostor_margin":0.13007860073158817,"rank1_five_query_centroid_gallery":0.8709677419354839,"rank1_five_query_individual_gallery":0.8709677419354839,"rank1_single_query_centroid_gallery":0.8580645161290321,"rank1_single_query_individual_gallery":0.8709677419354839},"PST/42/2/S04/S07":{"image_mapr":0.5867849460724862,"image_rank1":0.6516129032258065,"mean_score_rank1":0.6935483870967742,"mean_true_vs_impostor_margin":0.06983803693325288,"rank1_five_query_centroid_gallery":0.6935483870967742,"rank1_five_query_individual_gallery":0.6774193548387096,"rank1_single_query_centroid_gallery":0.6677419354838708,"rank1_single_query_individual_gallery":0.6516129032258065},"PST/42/2/S05/S06":{"image_mapr":0.9236236558998785,"image_rank1":0.9645161290322579,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.210305237481671,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.9838709677419356,"rank1_single_query_centroid_gallery":0.9580645161290322,"rank1_single_query_individual_gallery":0.9645161290322579},"PST/42/2/S05/S07":{"image_mapr":0.8418817203756302,"image_rank1":0.896774193548387,"mean_score_rank1":0.9516129032258064,"mean_true_vs_impostor_margin":0.1479441425012004,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.9193548387096775,"rank1_single_query_centroid_gallery":0.9032258064516128,"rank1_single_query_individual_gallery":0.896774193548387},"PST/42/2/S06/S07":{"image_mapr":0.9944623656426708,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.343806431226192,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/42/3/S04/S05":{"image_mapr":0.979354838632768,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.30074108954398865,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9935483870967743,"rank1_single_query_individual_gallery":0.9935483870967743},"PST/42/3/S04/S06":{"image_mapr":0.8014516124321568,"image_rank1":0.8612903225806451,"mean_score_rank1":0.8709677419354839,"mean_true_vs_impostor_margin":0.12732375004599172,"rank1_five_query_centroid_gallery":0.8709677419354839,"rank1_five_query_individual_gallery":0.8548387096774194,"rank1_single_query_centroid_gallery":0.867741935483871,"rank1_single_query_individual_gallery":0.8612903225806451},"PST/42/3/S04/S07":{"image_mapr":0.6442258058920983,"image_rank1":0.7612903225806451,"mean_score_rank1":0.7580645161290324,"mean_true_vs_impostor_margin":0.07174464911222458,"rank1_five_query_centroid_gallery":0.7580645161290324,"rank1_five_query_individual_gallery":0.8064516129032258,"rank1_single_query_centroid_gallery":0.7419354838709676,"rank1_single_query_individual_gallery":0.7612903225806451},"PST/42/3/S05/S06":{"image_mapr":0.9584838708466098,"image_rank1":0.9935483870967743,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.2620645100551267,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9903225806451611,"rank1_single_query_individual_gallery":0.9935483870967743},"PST/42/3/S05/S07":{"image_mapr":0.887774193834874,"image_rank1":0.9258064516129032,"mean_score_rank1":0.9516129032258064,"mean_true_vs_impostor_margin":0.17414333656910927,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9193548387096775,"rank1_single_query_individual_gallery":0.9258064516129032},"PST/42/3/S06/S07":{"image_mapr":0.9884838710100421,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.34381480048741064,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9903225806451611,"rank1_single_query_individual_gallery":0.9967741935483871},"PST/42/4/S04/S05":{"image_mapr":0.9862365591910576,"image_rank1":0.9967741935483871,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.31403463901050627,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":0.9967741935483871},"PST/42/4/S04/S06":{"image_mapr":0.7569784946883878,"image_rank1":0.829032258064516,"mean_score_rank1":0.8870967741935484,"mean_true_vs_impostor_margin":0.14179193488051814,"rank1_five_query_centroid_gallery":0.8870967741935484,"rank1_five_query_individual_gallery":0.9032258064516128,"rank1_single_query_centroid_gallery":0.8548387096774194,"rank1_single_query_individual_gallery":0.829032258064516},"PST/42/4/S04/S07":{"image_mapr":0.6610967737628567,"image_rank1":0.7193548387096774,"mean_score_rank1":0.7419354838709676,"mean_true_vs_impostor_margin":0.08925442311071581,"rank1_five_query_centroid_gallery":0.7419354838709676,"rank1_five_query_individual_gallery":0.7580645161290324,"rank1_single_query_centroid_gallery":0.7516129032258064,"rank1_single_query_individual_gallery":0.7193548387096774},"PST/42/4/S05/S06":{"image_mapr":0.9662903224845085,"image_rank1":0.9903225806451611,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.24645303415675318,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9935483870967743,"rank1_single_query_individual_gallery":0.9903225806451611},"PST/42/4/S05/S07":{"image_mapr":0.8953010751162807,"image_rank1":0.9419354838709676,"mean_score_rank1":0.9838709677419356,"mean_true_vs_impostor_margin":0.18742297104289454,"rank1_five_query_centroid_gallery":0.9838709677419356,"rank1_five_query_individual_gallery":0.967741935483871,"rank1_single_query_centroid_gallery":0.9516129032258064,"rank1_single_query_individual_gallery":0.9419354838709676},"PST/42/4/S06/S07":{"image_mapr":0.9959999999692364,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.36586259954398676,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/42/5/S04/S05":{"image_mapr":0.9709999999692365,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.30204417700729064,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0},"PST/42/5/S04/S06":{"image_mapr":0.7623655912183945,"image_rank1":0.8419354838709677,"mean_score_rank1":0.8387096774193549,"mean_true_vs_impostor_margin":0.12628291987123028,"rank1_five_query_centroid_gallery":0.8387096774193549,"rank1_five_query_individual_gallery":0.8548387096774194,"rank1_single_query_centroid_gallery":0.8322580645161292,"rank1_single_query_individual_gallery":0.8419354838709677},"PST/42/5/S04/S07":{"image_mapr":0.6122795697085318,"image_rank1":0.7290322580645161,"mean_score_rank1":0.7580645161290324,"mean_true_vs_impostor_margin":0.06299075912083349,"rank1_five_query_centroid_gallery":0.7580645161290324,"rank1_five_query_individual_gallery":0.7580645161290324,"rank1_single_query_centroid_gallery":0.7225806451612903,"rank1_single_query_individual_gallery":0.7290322580645161},"PST/42/5/S05/S06":{"image_mapr":0.9699354838363589,"image_rank1":0.9870967741935485,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.2513891710389045,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":0.9870967741935485,"rank1_single_query_individual_gallery":0.9870967741935485},"PST/42/5/S05/S07":{"image_mapr":0.8770107527221402,"image_rank1":0.9193548387096775,"mean_score_rank1":0.9516129032258064,"mean_true_vs_impostor_margin":0.17286828482343305,"rank1_five_query_centroid_gallery":0.9516129032258064,"rank1_five_query_individual_gallery":0.9354838709677421,"rank1_single_query_centroid_gallery":0.9258064516129032,"rank1_single_query_individual_gallery":0.9193548387096775},"PST/42/5/S06/S07":{"image_mapr":0.9916236559037236,"image_rank1":1.0,"mean_score_rank1":1.0,"mean_true_vs_impostor_margin":0.3539749995354683,"rank1_five_query_centroid_gallery":1.0,"rank1_five_query_individual_gallery":1.0,"rank1_single_query_centroid_gallery":1.0,"rank1_single_query_individual_gallery":1.0}},"roles":{"1":{"test":["2410488","2410583","2410586","2410593","2410697","2410726","2410734","2410776","2410786","2410909","2410912","2410924","2410936","2410940","2410946","2410948","2410960","2410961","2410962","2410965","2410968","2410974","2410977","2410983","2410984","2411000","2411269","2411434","2411569","2411581","2411710","2411772","2411833","2411884","2643102","2643110","2643175","2643179","2643190","2643419","2643421","2643433","2643443","2643452","4946614","4946640","4946643","4946650","4946653","4946664","4946666","4946690","4946694","4946808","4946816","4946842","4946851","4946852","4946859","4946860","4946877","4946882","4947314"],"train":["2410518","2410543","2410550","2410555","2410566","2410577","2410579","2410585","2410592","2410603","2410620","2410656","2410657","2410684","2410738","2410777","2410902","2410910","2410914","2410917","2410918","2410920","2410921","2410922","2410923","2410926","2410927","2410928","2410933","2410943","2410949","2410954","2410956","2410959","2410964","2410972","2410973","2410980","2410988","2410991","2410994","2410995","2410997","2410999","2411115","2411123","2411177","2411208","2411225","2411254","2411256","2411281","2411300","2411452","2411458","2411530","2411531","2411566","2411580","2411592","2411598","2411731","2411762","2411782","2411803","2411805","2411806","2411836","2411842","2411852","2411859","2411863","2411879","2411896","2411897","2643107","2643111","2643112","2643113","2643118","2643121","2643124","2643125","2643128","2643134","2643135","2643136","2643144","2643158","2643162","2643166","2643169","2643176","2643180","2643191","2643195","2643404","2643406","2643409","2643411","2643425","2643426","2643438","2643440","2643445","2643449","2643450","2643470","2643480","2643491","2643495","2643499","4946602","4946603","4946606","4946607","4946611","4946612","4946613","4946616","4946618","4946621","4946624","4946629","4946631","4946633","4946637","4946642","4946645","4946648","4946652","4946654","4946655","4946656","4946660","4946662","4946663","4946669","4946670","4946671","4946678","4946679","4946680","4946681","4946683","4946684","4946688","4946689","4946692","4946696","4946697","4946698","4946699","4946700","4946807","4946810","4946812","4946820","4946826","4946827","4946831","4946833","4946834","4946837","4946845","4946846","4946850","4946857","4946862","4946864","4946865","4946866","4946871","4946872","4946873","4946875","4946885","4946886","4946887","4946889","4946891","4946897","4946899","5076001","5076003","5076007"],"validation":["2410419","2410512","2410514","2410522","2410573","2410575","2410634","2410648","2410664","2410695","2410696","2410765","2410784","2410934","2410938","2410944","2410957","2410981","2410982","2410986","2410990","2410993","2411122","2411149","2411184","2411213","2411223","2411277","2411410","2411426","2411460","2411495","2411504","2411506","2411534","2411557","2411802","2411820","2411867","2643108","2643109","2643147","2643150","2643155","2643167","2643405","2643446","2643458","2643460","2643478","4946601","4946617","4946620","4946634","4946636","4946641","4946661","4946841","4946888","4946892","4946895","4946898"]},"2":{"test":["2410419","2410512","2410514","2410522","2410573","2410575","2410634","2410648","2410664","2410695","2410696","2410765","2410784","2410934","2410938","2410944","2410957","2410981","2410982","2410986","2410990","2410993","2411122","2411149","2411184","2411213","2411223","2411277","2411410","2411426","2411460","2411495","2411504","2411506","2411534","2411557","2411802","2411820","2411867","2643108","2643109","2643147","2643150","2643155","2643167","2643405","2643446","2643458","2643460","2643478","4946601","4946617","4946620","4946634","4946636","4946641","4946661","4946841","4946888","4946892","4946895","4946898"],"train":["2410488","2410518","2410543","2410566","2410577","2410579","2410583","2410585","2410586","2410592","2410593","2410603","2410657","2410697","2410726","2410734","2410738","2410776","2410777","2410786","2410902","2410909","2410912","2410914","2410920","2410921","2410922","2410923","2410924","2410926","2410928","2410936","2410940","2410943","2410946","2410948","2410949","2410954","2410956","2410959","2410960","2410961","2410962","2410964","2410965","2410968","2410972","2410973","2410974","2410977","2410980","2410983","2410984","2410988","2410999","2411000","2411115","2411123","2411177","2411208","2411254","2411269","2411281","2411300","2411434","2411458","2411566","2411569","2411580","2411581","2411598","2411710","2411731","2411772","2411803","2411805","2411833","2411836","2411842","2411852","2411879","2411884","2411897","2643102","2643110","2643111","2643113","2643125","2643128","2643134","2643135","2643136","2643144","2643162","2643169","2643175","2643176","2643179","2643180","2643190","2643191","2643195","2643409","2643419","2643421","2643425","2643433","2643440","2643443","2643445","2643449","2643452","2643470","2643480","2643491","2643495","4946603","4946606","4946607","4946612","4946614","4946616","4946618","4946621","4946624","4946629","4946631","4946633","4946640","4946642","4946643","4946650","4946652","4946653","4946654","4946660","4946662","4946664","4946666","4946669","4946670","4946671","4946680","4946681","4946683","4946684","4946690","4946692","4946694","4946696","4946697","4946698","4946699","4946700","4946807","4946808","4946812","4946816","4946820","4946826","4946827","4946831","4946833","4946834","4946837","4946842","4946845","4946846","4946850","4946851","4946852","4946859","4946860","4946862","4946864","4946865","4946866","4946871","4946873","4946877","4946882","4946885","4946886","4946891","4946897","4946899","4947314"],"validation":["2410550","2410555","2410620","2410656","2410684","2410910","2410917","2410918","2410927","2410933","2410991","2410994","2410995","2410997","2411225","2411256","2411452","2411530","2411531","2411592","2411762","2411782","2411806","2411859","2411863","2411896","2643107","2643112","2643118","2643121","2643124","2643158","2643166","2643404","2643406","2643411","2643426","2643438","2643450","2643499","4946602","4946611","4946613","4946637","4946645","4946648","4946655","4946656","4946663","4946678","4946679","4946688","4946689","4946810","4946857","4946872","4946875","4946887","4946889","5076001","5076003","5076007"]},"3":{"test":["2410550","2410555","2410620","2410656","2410684","2410910","2410917","2410918","2410927","2410933","2410991","2410994","2410995","2410997","2411225","2411256","2411452","2411530","2411531","2411592","2411762","2411782","2411806","2411859","2411863","2411896","2643107","2643112","2643118","2643121","2643124","2643158","2643166","2643404","2643406","2643411","2643426","2643438","2643450","2643499","4946602","4946611","4946613","4946637","4946645","4946648","4946655","4946656","4946663","4946678","4946679","4946688","4946689","4946810","4946857","4946872","4946875","4946887","4946889","5076001","5076003","5076007"],"train":["2410419","2410488","2410512","2410514","2410518","2410522","2410543","2410566","2410573","2410575","2410577","2410579","2410583","2410585","2410586","2410592","2410593","2410634","2410648","2410664","2410695","2410696","2410697","2410726","2410734","2410765","2410776","2410784","2410786","2410902","2410909","2410912","2410921","2410924","2410928","2410934","2410936","2410938","2410940","2410943","2410944","2410946","2410948","2410949","2410954","2410957","2410960","2410961","2410962","2410965","2410968","2410972","2410974","2410977","2410981","2410982","2410983","2410984","2410986","2410988","2410990","2410993","2411000","2411122","2411123","2411149","2411177","2411184","2411208","2411213","2411223","2411254","2411269","2411277","2411410","2411426","2411434","2411458","2411460","2411495","2411504","2411506","2411534","2411557","2411566","2411569","2411580","2411581","2411598","2411710","2411731","2411772","2411802","2411803","2411805","2411820","2411833","2411836","2411842","2411867","2411879","2411884","2411897","2643102","2643108","2643109","2643110","2643111","2643113","2643125","2643128","2643136","2643147","2643150","2643155","2643167","2643169","2643175","2643179","2643190","2643195","2643405","2643409","2643419","2643421","2643425","2643433","2643443","2643446","2643449","2643452","2643458","2643460","2643470","2643478","4946601","4946612","4946614","4946617","4946620","4946624","4946629","4946634","4946636","4946640","4946641","4946643","4946650","4946653","4946654","4946661","4946664","4946666","4946670","4946690","4946694","4946698","4946700","4946808","4946812","4946816","4946826","4946827","4946831","4946834","4946837","4946841","4946842","4946845","4946850","4946851","4946852","4946859","4946860","4946865","4946871","4946873","4946877","4946882","4946886","4946888","4946891","4946892","4946895","4946898","4946899","4947314"],"validation":["2410603","2410657","2410738","2410777","2410914","2410920","2410922","2410923","2410926","2410956","2410959","2410964","2410973","2410980","2410999","2411115","2411281","2411300","2411852","2643134","2643135","2643144","2643162","2643176","2643180","2643191","2643440","2643445","2643480","2643491","2643495","4946603","4946606","4946607","4946616","4946618","4946621","4946631","4946633","4946642","4946652","4946660","4946662","4946669","4946671","4946680","4946681","4946683","4946684","4946692","4946696","4946697","4946699","4946807","4946820","4946833","4946846","4946862","4946864","4946866","4946885","4946897"]},"4":{"test":["2410603","2410657","2410738","2410777","2410914","2410920","2410922","2410923","2410926","2410956","2410959","2410964","2410973","2410980","2410999","2411115","2411281","2411300","2411852","2643134","2643135","2643144","2643162","2643176","2643180","2643191","2643440","2643445","2643480","2643491","2643495","4946603","4946606","4946607","4946616","4946618","4946621","4946631","4946633","4946642","4946652","4946660","4946662","4946669","4946671","4946680","4946681","4946683","4946684","4946692","4946696","4946697","4946699","4946807","4946820","4946833","4946846","4946862","4946864","4946866","4946885","4946897"],"train":["2410419","2410488","2410512","2410514","2410522","2410550","2410555","2410573","2410575","2410583","2410586","2410593","2410620","2410634","2410648","2410656","2410664","2410684","2410695","2410696","2410697","2410726","2410734","2410765","2410776","2410784","2410786","2410909","2410910","2410912","2410917","2410918","2410924","2410927","2410933","2410934","2410936","2410938","2410940","2410944","2410946","2410948","2410957","2410960","2410961","2410962","2410965","2410968","2410974","2410977","2410981","2410982","2410983","2410984","2410986","2410990","2410991","2410993","2410994","2410995","2410997","2411000","2411122","2411149","2411184","2411213","2411223","2411225","2411256","2411269","2411277","2411410","2411426","2411434","2411452","2411460","2411495","2411504","2411506","2411530","2411531","2411534","2411557","2411569","2411581","2411592","2411710","2411762","2411772","2411782","2411802","2411806","2411820","2411833","2411859","2411863","2411867","2411884","2411896","2643102","2643107","2643108","2643109","2643110","2643112","2643118","2643121","2643124","2643147","2643150","2643155","2643158","2643166","2643167","2643175","2643179","2643190","2643404","2643405","2643406","2643411","2643419","2643421","2643426","2643433","2643438","2643443","2643446","2643450","2643452","2643458","2643460","2643478","2643499","4946601","4946602","4946611","4946613","4946614","4946617","4946620","4946634","4946636","4946637","4946640","4946641","4946643","4946645","4946648","4946650","4946653","4946655","4946656","4946661","4946663","4946664","4946666","4946678","4946679","4946688","4946689","4946690","4946694","4946808","4946810","4946816","4946841","4946842","4946851","4946852","4946857","4946859","4946860","4946872","4946875","4946877","4946882","4946887","4946888","4946889","4946892","4946895","4946898","4947314","5076001","5076003","5076007"],"validation":["2410518","2410543","2410566","2410577","2410579","2410585","2410592","2410902","2410921","2410928","2410943","2410949","2410954","2410972","2410988","2411123","2411177","2411208","2411254","2411458","2411566","2411580","2411598","2411731","2411803","2411805","2411836","2411842","2411879","2411897","2643111","2643113","2643125","2643128","2643136","2643169","2643195","2643409","2643425","2643449","2643470","4946612","4946624","4946629","4946654","4946670","4946698","4946700","4946812","4946826","4946827","4946831","4946834","4946837","4946845","4946850","4946865","4946871","4946873","4946886","4946891","4946899"]},"5":{"test":["2410518","2410543","2410566","2410577","2410579","2410585","2410592","2410902","2410921","2410928","2410943","2410949","2410954","2410972","2410988","2411123","2411177","2411208","2411254","2411458","2411566","2411580","2411598","2411731","2411803","2411805","2411836","2411842","2411879","2411897","2643111","2643113","2643125","2643128","2643136","2643169","2643195","2643409","2643425","2643449","2643470","4946612","4946624","4946629","4946654","4946670","4946698","4946700","4946812","4946826","4946827","4946831","4946834","4946837","4946845","4946850","4946865","4946871","4946873","4946886","4946891","4946899"],"train":["2410419","2410512","2410514","2410522","2410550","2410555","2410573","2410575","2410603","2410620","2410634","2410648","2410656","2410657","2410664","2410684","2410695","2410696","2410738","2410765","2410777","2410784","2410910","2410914","2410917","2410918","2410920","2410922","2410923","2410926","2410927","2410933","2410934","2410938","2410944","2410956","2410957","2410959","2410964","2410973","2410980","2410981","2410982","2410986","2410990","2410991","2410993","2410994","2410995","2410997","2410999","2411115","2411122","2411149","2411184","2411213","2411223","2411225","2411256","2411277","2411281","2411300","2411410","2411426","2411452","2411460","2411495","2411504","2411506","2411530","2411531","2411534","2411557","2411592","2411762","2411782","2411802","2411806","2411820","2411852","2411859","2411863","2411867","2411896","2643107","2643108","2643109","2643112","2643118","2643121","2643124","2643134","2643135","2643144","2643147","2643150","2643155","2643158","2643162","2643166","2643167","2643176","2643180","2643191","2643404","2643405","2643406","2643411","2643426","2643438","2643440","2643445","2643446","2643450","2643458","2643460","2643478","2643480","2643491","2643495","2643499","4946601","4946602","4946603","4946606","4946607","4946611","4946613","4946616","4946617","4946618","4946620","4946621","4946631","4946633","4946634","4946636","4946637","4946641","4946642","4946645","4946648","4946652","4946655","4946656","4946660","4946661","4946662","4946663","4946669","4946671","4946678","4946679","4946680","4946681","4946683","4946684","4946688","4946689","4946692","4946696","4946697","4946699","4946807","4946810","4946820","4946833","4946841","4946846","4946857","4946862","4946864","4946866","4946872","4946875","4946885","4946887","4946888","4946889","4946892","4946895","4946897","4946898","5076001","5076003","5076007"],"validation":["2410488","2410583","2410586","2410593","2410697","2410726","2410734","2410776","2410786","2410909","2410912","2410924","2410936","2410940","2410946","2410948","2410960","2410961","2410962","2410965","2410968","2410974","2410977","2410983","2410984","2411000","2411269","2411434","2411569","2411581","2411710","2411772","2411833","2411884","2643102","2643110","2643175","2643179","2643190","2643419","2643421","2643433","2643443","2643452","4946614","4946640","4946643","4946650","4946653","4946664","4946666","4946690","4946694","4946808","4946816","4946842","4946851","4946852","4946859","4946860","4946877","4946882","4947314"]}},"roles_hash":"131a82ca9914dcc1db1b7f00fb1fbc551d35136a0673e342ef9630bb40747e4e","settings":{"base_runner":"/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2/run_distillation_two_studies.py","cache_gib":3.0,"data_root":"/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2/data","device":"cuda:0","eval_workers":0,"fast_s8":true,"folds":[1,2,3,4,5],"jobs":4,"out":"/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2/outputs/study8_cst_refinement_v1","pretrained_offline_workers":true,"previous_out":"/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2/outputs/reviewer_three_seeds_parallel","primary_policy":"native","root":"/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2","seeds":[42,123,2026],"study7_out":"/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2/outputs/distillation_two_studies_v3","threads":1,"workers":2},"source_files_sha256":{"matched_seed_fold_metrics.csv":"044468002c48867dc94e2cc79301c5728966dab62c747714eb2e00143968ba26","old_P08":"0b67654446fa229b0a31b77e8bed789c08aa56e61d813a365bf1374a290509b5","study8_v3":"b457f56c7abe883f85f75a6a66a5494aec701127bb446c339257ee5ae0c65217"},"source_hashes":{"reviewer_eval_cache.py":"1912830e7258f31be6dedf56e2475c0b3f2f275fb08052158b26d6b5b9b5b47a","reviewer_reference.json":"e6818c58f3c970851aa36e670bdddf884165a273e07916fe0d3e9db227a440f7","reviewer_reports.py":"c60cdd3656dcfc0f5045681fad8c2cf4437a6bfff6b3b37da109ba664c37d700","reviewer_s8.py":"f572b3c7e4e140df78f8916f186266eb566fd27452e0be4dd86113e77b52110e","run_reviewer_three_seeds.py":"5632a276675f4e92f0549b408f7726856eab69123a9b44b290f478f1caa94985","src/__init__.py":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855","src/augmentations.py":"0df74069e8cba1bdcbfcfd34cefd55de0262eb68c75d8337b46c5c8590a73ac8","src/causal_identity_disjoint_temporal_cv_rankme.py":"bac538b9769dd677a6f43cba6bf1cb1c8f7807b96d612bcc2f7b052b44b66ce4","src/data.py":"7baa5ff5830323b6efdf51381f8dd15206757382db071c1e3991fd94b49399c8","src/encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py":"5dd59cae9b2285cf9865665ac09ec28cb648c01f4e42bcc2fb8d8b57bd75622f","src/losses.py":"ec680a90b99b6aa3bbcac7dc4c6b4c3f80a7bbdac784e5b60c7e0a2c7952896c","src/main_baseline_identity_disjoint_temporal_cv_V6_full_gallery_test_valid_all.py":"fc71cbd45922f569d45314485421fb926de42e81023d2845058f87417fd24245","src/main_continual_identity_disjoint_temporal_cv_sixway_ablation_rerun.py":"e6414043ad9c5f507802c501f03c0928b5b43f930fe0bdd39e04ab4c722d933a","src/model.py":"7d072c7959b72746376ef5222335401f431222d8395fa18c7673d200de33d285","src/run_cst_sixway_ablation_identity_disjoint_temporal_cv_rerun.py":"a58bda76907c5640065cc1836de7afae88d3f9ce4eb35fb1658b5831d85b65fb","src/samplers.py":"850430e5dd299a4029a5bd37d426568a54dac1e26e60a5cab3f0f8f365c97ed7","src/utils.py":"c7259998d7a7cb765e9c799f874364554c72c5b6b85ce83c7f3a22b23e9b97ef"},"study8_protocol":"v3_common_runtime_native_amp_benchmark_off","study8_reference_id":"31f34198eedda63fce1adb0031f86722a13b9196193c5a7a268dc192fa275ce6","study8_stages":[{"checkpoint_sha256":"4196258074335e81ee589f793a5349b3c2a52f4dd0cfb0c32afb56340e7eee3c","config_hash":"05ccb5993814e286ee573e202c9eab578adfa1432194c1bc1d30329feaad7f89","fold":1,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_01/S04","run_spec_sha256":"f2b1549529c1e8169f8c371c7fe10a6329af7b9f8438f29fa4dcea2c40cd05f5","seed":42,"selected_epoch":107,"source_session":"S04","stage_marker_sha256":"6e7936eb50e2ab6e503427198306840dc6d8a2066321a8765aa929333e68133b","targets":["S05","S06","S07"],"validation_marker_sha256":"c9086343d0d0faf98d6f5261662674995eb713618e495ef65f1289a2486d11ab","validation_raw_sha256":"4e249e8623ec57ac15be9bd1fa64e9c6a31134937a2eb767efbb357278abc827","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"ce0bb93d32cc76a6a2b7a5f5fe83b3843000dfa506f28bb1c443784c9cfcbec6","config_hash":"05ccb5993814e286ee573e202c9eab578adfa1432194c1bc1d30329feaad7f89","fold":1,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_01/S05","run_spec_sha256":"d9107614e1aba981f78db9ee29eb26dcd4aa25e552b513cb8fbaeabb0f345408","seed":42,"selected_epoch":107,"source_session":"S05","stage_marker_sha256":"ba83e64512f38b05d22093702a3dd0363c56a9b306bd032591ba1d1b64b1778c","targets":["S06","S07"],"validation_marker_sha256":"14994526fad72b4e460a07a5ce1ddaccc45d0f8bbb87b52317266e45384ded29","validation_raw_sha256":"0569b90b5d01511a9ca5e81f66a9065af77e2deecb61cb831802a273b751fcc0","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"522dc3c15ca0f095e84f222aa0c2b3c6dcca42fb86fbf85945269ba1afd853e7","config_hash":"05ccb5993814e286ee573e202c9eab578adfa1432194c1bc1d30329feaad7f89","fold":1,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_01/S06","run_spec_sha256":"83677390f4efaf48de43fd3eef8f81f20c95bd321f84180272c8bc150cdf3245","seed":42,"selected_epoch":92,"source_session":"S06","stage_marker_sha256":"29d314f2d65fd4186c1d0431721bf501cb66b73c214e9e576f541376ca026911","targets":["S07"],"validation_marker_sha256":"110f6e7de22bbe82edd7aa68e3c97d237e2528423483d63f3da3ebc693b0b4c3","validation_raw_sha256":"765fc1caa03938512223cb40eeda7e293cd3f923248ccc37229bd43ef0f7a52e","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"b85bfe62021d6ae81cbceaed620cc9a93e8734787e6f738d85a238d644374b15","config_hash":"505d4699917b05b7e7ea66e6ec8cfff41fbd1c0abd7065c89c453c60e65a94b4","fold":2,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_02/S04","run_spec_sha256":"af71e7e2d2eba2fb6ce6c4ff89a4e18a208aea8f9202b4710f015631516894ba","seed":42,"selected_epoch":134,"source_session":"S04","stage_marker_sha256":"69a5a53a97d8c25a02b88cac770fca27df239cdff194622b5e8438c2b1b75abe","targets":["S05","S06","S07"],"validation_marker_sha256":"4b3398fd705ecb3d9329d7d54cebaf956e62370b431976627029efdfa66b8e38","validation_raw_sha256":"36a7e6e910ca77e7f5ab310ffb6e105101b1f4a002e5c16a3c31992262f59168","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"d209a1f0c81bb0f29329b77769c40efe6c0d4557c40af9b1d65b35cf8f2dea74","config_hash":"505d4699917b05b7e7ea66e6ec8cfff41fbd1c0abd7065c89c453c60e65a94b4","fold":2,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_02/S05","run_spec_sha256":"4b46a58304c77041f5b4f0ec948b6105b26f4ba3fe93c4bf999c5e62853c84f1","seed":42,"selected_epoch":95,"source_session":"S05","stage_marker_sha256":"8d3bee0f0406b172a22b82f5f9fc0e5f9daba4bc3b8d4d12c396a08ffa98b0ec","targets":["S06","S07"],"validation_marker_sha256":"701803fd7224a0874485d6d46fc78be40ef05bc74f16d2ad30cfc8677fc0b37e","validation_raw_sha256":"82523ff788e95bae4aac7e1890b5d822e2d2b8aef968bf1ad77e8bf0214b00c5","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"e019c255b539fa652e181e793d95bc580aa0b7633bca2daf1ae8cefcb7d1d035","config_hash":"505d4699917b05b7e7ea66e6ec8cfff41fbd1c0abd7065c89c453c60e65a94b4","fold":2,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_02/S06","run_spec_sha256":"490670fd058ac6b94189939dad1ddee7da5f7524ba825ac43d93e4996b4ec8d5","seed":42,"selected_epoch":70,"source_session":"S06","stage_marker_sha256":"6ca7845017935f24636e309c8e47d018da5165fdb8a368934f9af2c376b1f8a8","targets":["S07"],"validation_marker_sha256":"29f9937a4d0ca4eb71e663afdde8444c1f10b4f0ea5bd95b1fea5dca3a30931c","validation_raw_sha256":"272c67d4c5e37dc953503c5a2474479a81639c94a9c3b6b8659d4fa1d0966c9e","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"1e9a357a034f051ae8411c32d16ec4a0a8b2abd3162098ec19d658b4ed163144","config_hash":"6cf7cff479d30a646401ca949c6338051e8769bb12802d1b8bea4235d60ff3b1","fold":3,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_03/S04","run_spec_sha256":"13a2fae238fcc106c61eea6c0bbe4cb63335b6f4a0ef052f31f3b147cbbefeac","seed":42,"selected_epoch":109,"source_session":"S04","stage_marker_sha256":"91e877dad9a430822d7550a9580c72ff20254041258aa4486ae2feb4cef5b211","targets":["S05","S06","S07"],"validation_marker_sha256":"318948a5dd0d069da59d0e6f93c52667bfdd40c242d3bbbdd3b41ecc60b6bd54","validation_raw_sha256":"ac0ca5b9678f02ae2a90b4ee1ab46c82048d9b0a6c47aace9f038a553d09969e","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"a2e0ae9212de4d21bf823add614b34199610a3c2bfd40dcdc001586e7828dc71","config_hash":"6cf7cff479d30a646401ca949c6338051e8769bb12802d1b8bea4235d60ff3b1","fold":3,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_03/S05","run_spec_sha256":"8ffff0b0ccdee23ba909f96dc95887ff37e8d07691c2697504bec1df47e826c8","seed":42,"selected_epoch":59,"source_session":"S05","stage_marker_sha256":"23d863fc656723494261517e7e21d3cf70be5bc3faa06d832b4d75426126f6f0","targets":["S06","S07"],"validation_marker_sha256":"10f3bd666175489b56e42587be9ff29f5f6edae7271e6f6f1f8cd03e98f2a892","validation_raw_sha256":"07a224b5ae5da306ba46cf6c5a5af8ec750a8c67d39ce1580172b9ed658f688f","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"7b5f5b47cf2a9ebd67231bf9c95efe4f882f8d8513a21102f6a68991a9d1368e","config_hash":"6cf7cff479d30a646401ca949c6338051e8769bb12802d1b8bea4235d60ff3b1","fold":3,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_03/S06","run_spec_sha256":"19a94357bc90d4b100cdcfc2c9c658e0273c92760dc97a73bab6cc1fd6df5528","seed":42,"selected_epoch":50,"source_session":"S06","stage_marker_sha256":"fb739e35635affa156b0029c718092430b5bfa0815ae33a9bf0a364c59572636","targets":["S07"],"validation_marker_sha256":"8cb53e84b21ecd3ac8a3d1a626d2c99396340851dead17f8529a549402d16ab4","validation_raw_sha256":"282b6aec1caf59a23ea6e9fc63a4572d56ac03379f3512bb2803455e3edcfde8","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"52b14bb3cebeb1710b158b6c3f5e0685e02d775c11472add6d6054dd34dbbeae","config_hash":"4d1f73b9e2382ba1ccda2afeecbaa3325f25e0c076411c49d1e9691c07423d79","fold":4,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_04/S04","run_spec_sha256":"8da58e9744991c6f282e4689447d7740f23152ba6cbd26beef7e058708f912c0","seed":42,"selected_epoch":107,"source_session":"S04","stage_marker_sha256":"a19eac39af8a8368b32cf2bd4025f70d00c33243b8f1cc2a34b8559bf05cebaa","targets":["S05","S06","S07"],"validation_marker_sha256":"04598be230503f7438003390e0a89eaf99d44ed9daeefb70f16bac3efdd23bd2","validation_raw_sha256":"b89f9f5532244c85ca420d94db45ba8ee839249b0cda39998dc60b6b4f132047","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"75de0389936dcb925633824b2982aa8f64358b85060c39e149832ce929d7db9d","config_hash":"4d1f73b9e2382ba1ccda2afeecbaa3325f25e0c076411c49d1e9691c07423d79","fold":4,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_04/S05","run_spec_sha256":"4e5ce163593cedd39d129d0d99e432abef7724bc34a7c0981631a9fe2933cc72","seed":42,"selected_epoch":117,"source_session":"S05","stage_marker_sha256":"5d7526a0a7a061449176c743e2cb9b01d6bf9aed31f954d68c3c35bd91a82033","targets":["S06","S07"],"validation_marker_sha256":"7e84cea6e8b45e03f83e05c98efff8629b781830ec5195410594f9cf825fc73f","validation_raw_sha256":"cc31597e5867cd46272bbc55604a7abd0f96a750eff0e1db48f64e7bd7f63d79","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"1cfc487239595f5c15cdf149035e5a93cf5067c7154ef0c075df608ba098f17e","config_hash":"4d1f73b9e2382ba1ccda2afeecbaa3325f25e0c076411c49d1e9691c07423d79","fold":4,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_04/S06","run_spec_sha256":"2617cd2f6cac607727f1b0ef20cd74755cfdf10d399a319f57738056fb64fdfa","seed":42,"selected_epoch":94,"source_session":"S06","stage_marker_sha256":"e8c1166b716bd8ec393d2a8ac2ddc508ccf54d5a7e2799ab9d4d48688b096ecc","targets":["S07"],"validation_marker_sha256":"46094d41632836088cbadf7d81899060954b68422f4476b2100c89ef4e241ce2","validation_raw_sha256":"b2a2dc8b9fc573dfd650a5950e985c416f80c1f550bd55b2a84315aa26570f20","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"e1caad05ca611e36856b2f6bb2e755629bbe822c3702bd81f66dac195ee3f4c3","config_hash":"3d116bd078d3eab00ac6599b5a952eb284792381e30a8fb9274b309e68489297","fold":5,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_05/S04","run_spec_sha256":"58f76218c4367222089884150501e1d6c5173b8e24a64ee08fc52b4282d5f284","seed":42,"selected_epoch":102,"source_session":"S04","stage_marker_sha256":"f5108bf11ea83b604b90896b101594aa2fbe332f433644baceaa22c17fc277a4","targets":["S05","S06","S07"],"validation_marker_sha256":"debc5ec99418c026de3cc8e493c214fa8e5944697899e53e60f22a21b57d925e","validation_raw_sha256":"0ebea8614d381eed8f08cc2537f02c7d7b340e8d9bc73f51c486eeafa780fdb5","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"87067749c1fdd13b72260cb2e7e542d655e75d09e3c8ef88e8e7df89bd05b424","config_hash":"3d116bd078d3eab00ac6599b5a952eb284792381e30a8fb9274b309e68489297","fold":5,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_05/S05","run_spec_sha256":"977761c8df355f2222fa0dca9f7d3ac56f93328bcb2452808bebc9ac0cd12845","seed":42,"selected_epoch":118,"source_session":"S05","stage_marker_sha256":"267c929e0acd5b20718c57c3361fa2a52a1ec43bb51a6a72075c7d9bf160f390","targets":["S06","S07"],"validation_marker_sha256":"6641092796b2aacf03c03df0d0f350f0b12b33403e5eeee3c872d1e5b134dd7e","validation_raw_sha256":"f2a026f66c5dd2855c83dd9f37163705374f22877e769b4eea8edbe298f7b6f3","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"bfceffacb1d1c99aa0dbc8b2f7993d1d6f227121502f71c42b3674d8cba3f07b","config_hash":"3d116bd078d3eab00ac6599b5a952eb284792381e30a8fb9274b309e68489297","fold":5,"relative_dir":"runs/seed_0042/kd06_replay_mean_decay50/fold_05/S06","run_spec_sha256":"ee2a4579a3bfde2974d76efdc7f7e3d78e8acd25036bb66bbb3d46799e2a39d3","seed":42,"selected_epoch":71,"source_session":"S06","stage_marker_sha256":"f448071ddca19a85708bcd0e955585f660287ee608cbc63cc7284d3badc8149f","targets":["S07"],"validation_marker_sha256":"74f8511edbf1c03ea13f90aa395774277b37ed35819da5a8fa5fe5bb94c5f9e9","validation_raw_sha256":"e1bbf18b8a4dedbc875b641de876cef92aff6f0be1285135f25280a793785f8c","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"47d4c3da61384bec6770c35ca4a47be15438f4a9be3bd125d7dd83607c81026c","config_hash":"bcdfec89e3fb200a2f52ef33e8f59971ce109150546304568aaba7f3a082df03","fold":1,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_01/S04","run_spec_sha256":"8160407803880d8b5270ad8c166f59b50837204409e92621b081144d0e146407","seed":123,"selected_epoch":169,"source_session":"S04","stage_marker_sha256":"94b7517cdd3800991aefe589b5653ef0843293e40ea9719c2485393b382a2b84","targets":["S05","S06","S07"],"validation_marker_sha256":"3746a0cda53bd37239808eb0dff4476d7d2cc84a4d609985443fadfd97c02f86","validation_raw_sha256":"32707881e1bb470e3547e92efcc91b6410c8b4658e75ab811fcf38711317beb8","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"492dee2a73e7559fa5cdd06e8e3b8ee48c22d5a1e269097087ed1dbe22261e2c","config_hash":"bcdfec89e3fb200a2f52ef33e8f59971ce109150546304568aaba7f3a082df03","fold":1,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_01/S05","run_spec_sha256":"e67c2a4f7e66818c736dbbca0a7a04943e715319c498fa9d093f1c9dbd60a999","seed":123,"selected_epoch":66,"source_session":"S05","stage_marker_sha256":"532c73c1f0bceb6030c78543ade2fb5dd5ab6a5d83b9cad249b6de685800de5c","targets":["S06","S07"],"validation_marker_sha256":"acf5257fdf40b0f355f0e1e13bff99a7f87d25eca4953171f65057c8be3482b8","validation_raw_sha256":"073de456b9035a37a95daab3aac150ccc10f645bf57802446d6035f308b2b557","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"a9496738a2cc1330d13a4507a9b4bf1c0b29d3bf1ce4bb79c472f5f7a6dfba19","config_hash":"bcdfec89e3fb200a2f52ef33e8f59971ce109150546304568aaba7f3a082df03","fold":1,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_01/S06","run_spec_sha256":"3220870709f3d4fe734d9d09adbb3151d4d0bc6e5f5a53dae70a5deb6845ee8e","seed":123,"selected_epoch":89,"source_session":"S06","stage_marker_sha256":"97f2940f1e3da4f07c8d5ac5cedb1bdbad3a2fdb7f65c4debb2e5fc760575212","targets":["S07"],"validation_marker_sha256":"2b59277d2ed4f69d56e07f0d84147dee8c61a64e2bcd9770b7896610b7bb1b96","validation_raw_sha256":"181f0202fa3ad52ef3453f0ad5a1b9808ece91471b4aeee669e8997f5761661e","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"423a4c8a51fd4d747ca46ce454ccc2269d16260d5ca11251913ddacaf4bcb037","config_hash":"afe209b9fdab7d29ed61c60c988681a51cc7ccf043539185cfb1432f9bcb7774","fold":2,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_02/S04","run_spec_sha256":"4188abd85dd3c279c906daceef47f71d915909a3c79e62ae8d397e9587632126","seed":123,"selected_epoch":104,"source_session":"S04","stage_marker_sha256":"06139fa302ab5e1c081ab05a6994472c4dc744a127079b094410d8642d9d1501","targets":["S05","S06","S07"],"validation_marker_sha256":"14619a11eef262539e354d8c4a80c2e657e992776d810ec92d7eae4b9cb5c031","validation_raw_sha256":"874038d85a2b98106c1dd406d77ddd79da5c55c269b373db8dc50d1c064d8095","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"3ebe3fc5dd3fbf9e5f3d54c046d062541492702692958afce814371b84a13420","config_hash":"afe209b9fdab7d29ed61c60c988681a51cc7ccf043539185cfb1432f9bcb7774","fold":2,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_02/S05","run_spec_sha256":"0cfd77917202376e17a9bc16a82eb4f92dfbdeb5727b461dbdeea616b22eaddb","seed":123,"selected_epoch":87,"source_session":"S05","stage_marker_sha256":"fe43b79b27b60c4be225d5a48cdc161a4e3e696916ade1cc2713892069ce35fc","targets":["S06","S07"],"validation_marker_sha256":"70450618e5f69a382f0477fa4637fc22ea7a152e2c9a4da41af2768bbf8835c2","validation_raw_sha256":"c55481d12a89a33a7d716e4ffe239f0c5749cdf56408965f041159b08ba20dc5","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"f889a5a5bf8a5f5105ebfbd5b1817c8d71b9c66acf082f5ffb53d873973c30c2","config_hash":"afe209b9fdab7d29ed61c60c988681a51cc7ccf043539185cfb1432f9bcb7774","fold":2,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_02/S06","run_spec_sha256":"e5fc1f55931bbf6107d8e0100779f53ab18d5a94284dd88bbdc7f03290243434","seed":123,"selected_epoch":71,"source_session":"S06","stage_marker_sha256":"f8c3951666772527f4fa07d10e4319f9e5d885aabd35eb828fcf9b0e1d4ccea0","targets":["S07"],"validation_marker_sha256":"513c363478050e9e6dae7f493aece1216e37ba473278878f73047b5a1aeea087","validation_raw_sha256":"ebb01822da6a8ec914565d7a6af1a62e880450460e5e053355398d793a2bfb62","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"12317427b5eed5ea9dd7ca1e8db0e094589713b8a0bf221f9388f7c96002e223","config_hash":"2f70e7831fb36bd2becfc66ddf94c10fb2360b92378f60e840a44debe1e90fcf","fold":3,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_03/S04","run_spec_sha256":"db5d524d139a8e145299bb5ca4d3ca806928c57bc87ed5f5c07674d1ea4d5177","seed":123,"selected_epoch":218,"source_session":"S04","stage_marker_sha256":"104001f04161cc293107607f87170adb02f6db152d8adbee0a7b1b35192a90ed","targets":["S05","S06","S07"],"validation_marker_sha256":"6a676bc2cc3a8849b38cc6a459742d664d775e1a7b5da1583c92eff573c1e9fe","validation_raw_sha256":"467e79811deb07f90bc20556bf4ed7f561c6d921bffcdeb7681f071d1bf8645b","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"2695d2cd5d3f8261343dde78236490e794b3df084fd8603c7b4f3b786a23cb50","config_hash":"2f70e7831fb36bd2becfc66ddf94c10fb2360b92378f60e840a44debe1e90fcf","fold":3,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_03/S05","run_spec_sha256":"ff956720f21862faa786092a58f61bc19afdcdfd531160e21076e44e55181ef2","seed":123,"selected_epoch":59,"source_session":"S05","stage_marker_sha256":"f0bc1075d34ff234f190176565bdedab546bd46bfd91d6c1fb2076914a62801e","targets":["S06","S07"],"validation_marker_sha256":"afd2704ca127cb705fae1d6da905f2b3cf517dcedf7fb0d6d58d57afb6e347f3","validation_raw_sha256":"48e9fac571134ad23d2e8ec31c87140d5f0761668b42e2c364c50bb4656255fa","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"125ee5f79d4ce92ec4e1423b1d8b59c8519caa80b7087caaa15badc25c92a3aa","config_hash":"2f70e7831fb36bd2becfc66ddf94c10fb2360b92378f60e840a44debe1e90fcf","fold":3,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_03/S06","run_spec_sha256":"d2eebfd8f5af4027bdac5fc04c7944094df7f993258bc06c51d4f437bfede6bd","seed":123,"selected_epoch":89,"source_session":"S06","stage_marker_sha256":"910df9d610a47e29b0a93831c7249ad38536a2c4a3e7a797e5b678d66a3d6b65","targets":["S07"],"validation_marker_sha256":"9037ed81a583f168d8cc8c15495db47005553c0d82f23ba963656b93a854b781","validation_raw_sha256":"c113c2b797ba6b5ad377a43cb003738703f58e6da83b6feb5ccc625bd5483abe","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"328e948a4d7663ac1a5383355dc06e5f29d55b15d63137dd022f437aa80e7cf3","config_hash":"a390e867e066923b57f973897af02353e1336ef285833dd1d413d6276d00403c","fold":4,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_04/S04","run_spec_sha256":"8851fc4eb1c7f42ea7d13ad75f08f93737f41ad29a21371af49b89fff2d065b0","seed":123,"selected_epoch":203,"source_session":"S04","stage_marker_sha256":"9d134b566c7a3e5b462a35be7844be05c4261ecf5ee9d60e94226918fb388c8e","targets":["S05","S06","S07"],"validation_marker_sha256":"b6a76b07e5dcf57c871080b97383c797b54cb67b66a111c997b01dfc09c3b56c","validation_raw_sha256":"67f174a08c919cad5e13225bde23bcd2e12b43f43bbecffa61af67f9eaff664b","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"8176e10db8fb2e82f75c8a5e842323baaa8a79604909da46d7cf927049e08478","config_hash":"a390e867e066923b57f973897af02353e1336ef285833dd1d413d6276d00403c","fold":4,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_04/S05","run_spec_sha256":"64532bf38a10d8a680ce209f8d569fc74b326837db730cde37445c26ac7d8baf","seed":123,"selected_epoch":82,"source_session":"S05","stage_marker_sha256":"2e854fe2b7a2c86c41eead193a60a68520635d273f2146a35f8c744805cac26a","targets":["S06","S07"],"validation_marker_sha256":"e4b53a60f1f5f73924233bb2bc8bd3391860ec480f073f947795ee0ea3543860","validation_raw_sha256":"ea460e9e8fb2be07182ac353b1c75e742f08d3e5e5782fb3ef58e3bdf07fb37f","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"a45b4c130ac9c9db59caf0ae0e4d44dc9e57f36728e6e359dcdae8bed327fec5","config_hash":"a390e867e066923b57f973897af02353e1336ef285833dd1d413d6276d00403c","fold":4,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_04/S06","run_spec_sha256":"945cdda669bdc2291b9ceceafbc52882e8e09c3130920dd391fc467fd49f4010","seed":123,"selected_epoch":124,"source_session":"S06","stage_marker_sha256":"27ec738dce2c54df2ce5c98accefa5b205358bae54eda1bdada0412730fb1d6e","targets":["S07"],"validation_marker_sha256":"44059ed976949f67b08175b4e51afde12e04aaa57bf2f2e1c7e1e00dd75f88e7","validation_raw_sha256":"50b8389cd37efcb2b75ed66f4cf1c4ab94623d358fa345d85c71cd310f5f1859","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"c20df9190d8027b2b5a2865e8b11121a7ee55339e2cf6318c0af1c52d265dc22","config_hash":"7adb79dfc5dd616d37c0355cdaa9272e5e4daf49aaab1aff496ed066bbad4d87","fold":5,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_05/S04","run_spec_sha256":"292b531445d5078b3474402be88782d7202031b937c87cced4bc82b179da290a","seed":123,"selected_epoch":92,"source_session":"S04","stage_marker_sha256":"de6f49cf625ba979696f8cff0a4b0e45f193ea95335fad1283787ca5a50a4fca","targets":["S05","S06","S07"],"validation_marker_sha256":"ad43f87377c57c0ab4ebe48664f7c125b5025f409d0dd4c2c728366f6707fb69","validation_raw_sha256":"046c3984d1e78e171b205a63dde8c4cc29859cc45415501663c936d504bd8739","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"04b43c1989629c6cc1e35bf1c841836a28128e769b252daf4d420930bc9fcaf7","config_hash":"7adb79dfc5dd616d37c0355cdaa9272e5e4daf49aaab1aff496ed066bbad4d87","fold":5,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_05/S05","run_spec_sha256":"51b3f67b07a8446db0c76dd3c0b0bacb36290ad41afdccbfe4198ff485184384","seed":123,"selected_epoch":77,"source_session":"S05","stage_marker_sha256":"a68f631adc4cda0cd4b179cf1bfb1260b003d668df6aca82e5c53a5dae4a13a5","targets":["S06","S07"],"validation_marker_sha256":"7f02c557400217c1e174eae66648c667b2f9337731feca8b5aa24b17c8d2e970","validation_raw_sha256":"1aea4aaec315b7cf86ed855eb35a933295c928632cfd495114a23b324556b320","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"3b57efa3e15bd217dc986b07eb57c03939e1b89e11fcd4e029703c52fabf3573","config_hash":"7adb79dfc5dd616d37c0355cdaa9272e5e4daf49aaab1aff496ed066bbad4d87","fold":5,"relative_dir":"runs/seed_0123/kd06_replay_mean_decay50/fold_05/S06","run_spec_sha256":"a460655537f2062c7c8232632581f84930cb1847390764fd3b8c22d267e51d50","seed":123,"selected_epoch":76,"source_session":"S06","stage_marker_sha256":"877375948a045f9d92604abea07039880da35c7d58a44679be7fbcf124efbf22","targets":["S07"],"validation_marker_sha256":"b173663a8688fdc32fbf8a1f89b7ce65a37af13b47b33c42406fdb1a79fb1859","validation_raw_sha256":"0c8d16622a894ef23b22ba1604a14d356f27050adacd07b3c453c394f2934cc5","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"7102887f5057033f8758f6af8bdb5a2a333e29c033b84d0d4d597b4c98394683","config_hash":"c412876817f897c0c0dfacb80565a9f6f80a6a16179907ec9e25c0b10989dc37","fold":1,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_01/S04","run_spec_sha256":"42ec13116e1e72be1c7dae33bbc1dbf06cf30ea3435460e92148a5a077666094","seed":2026,"selected_epoch":102,"source_session":"S04","stage_marker_sha256":"dfa5f8c9ce1d616f12b0b19b5e99b0461ca97f73f4c0965e79a598a8d4d7fdf6","targets":["S05","S06","S07"],"validation_marker_sha256":"2407e61a8382de17dc81cfadcc55629c133efc9a5f81fe4879fc65e37a1faafc","validation_raw_sha256":"4fc81acae043c5c2c8e10dc5b4f8c81faf362779735c0586761d41fe0ed40220","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"c57b4e22319a531fab810fc044c48162be4ffd4debdc99d03ee259da3558c7aa","config_hash":"c412876817f897c0c0dfacb80565a9f6f80a6a16179907ec9e25c0b10989dc37","fold":1,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_01/S05","run_spec_sha256":"27dfbc1826748d54b455ed4dcdfa50c685470014b895957cfb1c9e5d49704c56","seed":2026,"selected_epoch":53,"source_session":"S05","stage_marker_sha256":"5a3735d4ee1b54630a2b16c22282f8324c2ed260cc2cf294fd937fe2330df9b8","targets":["S06","S07"],"validation_marker_sha256":"3037520e7c87f63ac5d42e74a34af836d5ec9d745ecc474e95dd2e2122315e70","validation_raw_sha256":"fbfd85432d8572ba0b9a6236a1117bdf851a82720a88ef9915f95a79f96d47fd","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"7469d9adad08aed8594428e0a869ebc1bfd22fbe26a3cdf2a7ca172aaa18d848","config_hash":"c412876817f897c0c0dfacb80565a9f6f80a6a16179907ec9e25c0b10989dc37","fold":1,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_01/S06","run_spec_sha256":"40fe972aea97526b93a63a8d6462e96a48b4074ac633f52e78ac0f723491c01f","seed":2026,"selected_epoch":69,"source_session":"S06","stage_marker_sha256":"2da99505f55a4f06a735462eca429a0089210b1bc0aa70659c4b2a8353f95984","targets":["S07"],"validation_marker_sha256":"4247fd2be45fbcfef8a680513868b1fc7ac6ee398ad713ec21b4892cd8c8cedf","validation_raw_sha256":"48236e412f00c5e15b3b6bd6cec129396ce2a8aa4fe96cb0731e263cb89eea6e","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"b3eeec545c219fcfbb1592b021708ec0ff9c623258d131a22900d15d592c5f86","config_hash":"fc7174fcab195b30cf1f8844b1c844348e2b38ce265c4314a9abe165a380448f","fold":2,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_02/S04","run_spec_sha256":"5767650e7d386f52380609c2abf4023d2d0b0b40a228c63f70970f7b9e2b0da8","seed":2026,"selected_epoch":128,"source_session":"S04","stage_marker_sha256":"de0596dbcf2521a84222f054db5945887c993591377a80188f21daf16ddad00b","targets":["S05","S06","S07"],"validation_marker_sha256":"8656ae6aa0a032392556160fc736930fb5764b65727117e8eb653c915b3b95cf","validation_raw_sha256":"1a97169f75566b3db5d11336ed6da21a571abbfecff2c67c901cc260613b0932","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"b33f19fc0a586d6b9c768b6d9d6052d7e1291a668a980e159399b69868179d07","config_hash":"fc7174fcab195b30cf1f8844b1c844348e2b38ce265c4314a9abe165a380448f","fold":2,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_02/S05","run_spec_sha256":"1c9071a89c0e00cd25f5989019bce92a92d10a9214c1ce8e354ab100335e0723","seed":2026,"selected_epoch":101,"source_session":"S05","stage_marker_sha256":"d3b2d9f9e4bd8feca35fe40ecb15962fd30640f51c986151d236551b4f80e61c","targets":["S06","S07"],"validation_marker_sha256":"d6a2fcd2c7b683326f1fef1143e8b43c70b29c526e6f241966606505c5853436","validation_raw_sha256":"5ddb1e5df76af207b628e6840681b96f39228819f0ebd7f204ddcb21ed4a2d2f","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"03c7619363bc8314e06703ea833641bbb17d161757195e794fba9bb929bc287a","config_hash":"fc7174fcab195b30cf1f8844b1c844348e2b38ce265c4314a9abe165a380448f","fold":2,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_02/S06","run_spec_sha256":"4ae5e3693efc68ebb69c5067b7a4c0834cc3da7635ff3a4a231c507c467a276a","seed":2026,"selected_epoch":56,"source_session":"S06","stage_marker_sha256":"e0ca0d984aa0b773cc0d88e41195193ab306e0ecb1efdb4514babbd86045a51c","targets":["S07"],"validation_marker_sha256":"e4eb46748b0c9cd2a1bf549bf4d6b934f9b9a18c5c8819fd8ee6b21fabd0d7a0","validation_raw_sha256":"93a7a8b45d96aa8cb0e160c67bee42d299cb7fa73ad15dddd594d8e8fc1e0ca2","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"48ae95fcec8a4405d9c1224c1e323717347b36e1f1b02c720006575cf925e464","config_hash":"f81df359fd284a233d7ebd6c44ce678b13f5f8f492c9654940b3e82f36c542a4","fold":3,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_03/S04","run_spec_sha256":"75aa0d31904d433e89f2a1af8467ddaab045eeaf7195f2b7438b984810ec86c7","seed":2026,"selected_epoch":102,"source_session":"S04","stage_marker_sha256":"edb20378ca965bd9f11a409a7e1e77121f9f76b39fd01dee4ac1617c1ebb1bb2","targets":["S05","S06","S07"],"validation_marker_sha256":"927f6ffbcb7e7224a30dccad7417d4f0df62506d966fe74ebd4b4cf68f9b6f65","validation_raw_sha256":"baf14a25a5af2d9db9920b20e8b2fd16852b1d092b1b7219f6a5f49231417220","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"b1570459a3b18ae1779018f46a983e9e73b3c8f7392190ab25180a03aae4dd58","config_hash":"f81df359fd284a233d7ebd6c44ce678b13f5f8f492c9654940b3e82f36c542a4","fold":3,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_03/S05","run_spec_sha256":"67baac5109b09982febd63e79cd0d57845dff6986ccd4f71e5d75454060e27b6","seed":2026,"selected_epoch":53,"source_session":"S05","stage_marker_sha256":"92b6ac00366634fbd677ecfa2dd6ab9f9d9cdcb1ab47843c7361c25720e8b5fc","targets":["S06","S07"],"validation_marker_sha256":"1541dac8975e96091636d866d80d34fcfe7192ecc050458dfbc7455a2b57858a","validation_raw_sha256":"b2e95a4615c833a1f0087858161db495bc04a580424dc99ad88034c78dbdd581","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"a0ea90e9b011b04e7e1234ec26d9b110b9018c8df996d7dfa82319d364324707","config_hash":"f81df359fd284a233d7ebd6c44ce678b13f5f8f492c9654940b3e82f36c542a4","fold":3,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_03/S06","run_spec_sha256":"5c791334b1cb181b3327a59bc00aec21e88a0c41d12b3b2a8408b46a20eca8cf","seed":2026,"selected_epoch":107,"source_session":"S06","stage_marker_sha256":"e075350c3bd6ef3e982d9cc0bd965a393b6048fd88688ae32f754db11cb277d9","targets":["S07"],"validation_marker_sha256":"4690c1b4f4d6678a2fd04734816e8667ee31ae17d50a4ff413733d8ecaa0259e","validation_raw_sha256":"e491a9ab2a3f465d4590037d5527b9af3d409e53534e6323bca982b0f76bc641","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"a5dde36c2c2fc6f49fd308e30e77ac765fd3eaf5174ffe8987774a4c05e10923","config_hash":"0cc17d3d6a560fe2a5bb1e2e74176a2cbde625be6d1afce6f7a2b81bea9cabdd","fold":4,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_04/S04","run_spec_sha256":"a1b154446da10bccf40fbdc1aea0130d22d6d1c7a417ff0736e95aa20e10cc69","seed":2026,"selected_epoch":101,"source_session":"S04","stage_marker_sha256":"44e2143de962c80878c9693078c0bc0a564f0e38ff5b23555b88aff8aa33c457","targets":["S05","S06","S07"],"validation_marker_sha256":"e4cb895803b0d46a320fe764d4d5d74bb00a4bb765169b5cd6d6a2feea18e818","validation_raw_sha256":"9cbe8b40048e61504a87a9ee450c177f6032b21448e03b53fda1b9a6f479b1a3","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"ef1eee30ff252525eb438631a0107c8b7afde25855ca0c49c5007fbe630288a8","config_hash":"0cc17d3d6a560fe2a5bb1e2e74176a2cbde625be6d1afce6f7a2b81bea9cabdd","fold":4,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_04/S05","run_spec_sha256":"55b80a1356fc8435a2d038094e88197acb3e1d3fcec69f98d7bbc4d211f6c23f","seed":2026,"selected_epoch":75,"source_session":"S05","stage_marker_sha256":"c24677cdb8b961dd662fc1fc9ce0b9842bc48436206f6b9351e19c578a85f3ee","targets":["S06","S07"],"validation_marker_sha256":"1a84bc14162997507e5c494e4d02f4878a545fb755da99d5567a0ed1d3cc9c4a","validation_raw_sha256":"572076d45ab8c2eb55087a82b3d4793a0c5178bf677435d5d45e9c7fadabcec7","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"f33e0aa543021c812a3fc1b447d3c791e1547a7445bb3dfe5ae04f0d02343294","config_hash":"0cc17d3d6a560fe2a5bb1e2e74176a2cbde625be6d1afce6f7a2b81bea9cabdd","fold":4,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_04/S06","run_spec_sha256":"48d33a7978259de4b5532ea6d809e9bf52c123348435fa2eaa6b87cbc589da1e","seed":2026,"selected_epoch":84,"source_session":"S06","stage_marker_sha256":"6effa298f9501c0b07ecd854d5ac329b0b19280741875c80b8030b944680cc62","targets":["S07"],"validation_marker_sha256":"d8892daff22a3bd94f742dfabc3ea60ea9482fc07a60a3fac014728576817d6c","validation_raw_sha256":"df5862a7cf6b28b2ae96fa1744414e69e41aa291e70e90e06f3fd2e08d6ce498","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"36068e549885bae08dc8f1718e36fe2c94c69890d46fb7e3cbad8851b256aa54","config_hash":"de7f32792b94528906dd0d77ec248e64316a282ca4f6e9e2ca398ca8234ca42f","fold":5,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_05/S04","run_spec_sha256":"4c81bacaee5c01728e41f71413430554bd1dd4e8aab677dc371e54100af4bc6a","seed":2026,"selected_epoch":102,"source_session":"S04","stage_marker_sha256":"4af637fe6187d4760810a24eb39da7b005a031ef3c6e2e2efdf12a86bd0d73d0","targets":["S05","S06","S07"],"validation_marker_sha256":"f6ff8b8e919272438ef64c537047a312b0e6d0ac06939e9c30d45d16baebf6b2","validation_raw_sha256":"9850cc2ef332e58f1e63b9c1108c037ff8f529192d000b793f53e5ba0059e5da","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"42ffebbc54219ed8028186ed920a72b014703e7c62557a1fa8e13d6c7db0031a","config_hash":"de7f32792b94528906dd0d77ec248e64316a282ca4f6e9e2ca398ca8234ca42f","fold":5,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_05/S05","run_spec_sha256":"c0e03b7db28348c683807d45928c8bf79b004edd46a33290284676453b198063","seed":2026,"selected_epoch":53,"source_session":"S05","stage_marker_sha256":"aa346aa5b0a268dec124ac418d12deae33b5f8633c05b5c070bde79cc89760b7","targets":["S06","S07"],"validation_marker_sha256":"78764df024c6808bdbb084862eea1140de27c8d240381312e564ab570d474b6c","validation_raw_sha256":"c9b4453122e06703fe129ad2623cd0fd648378d2b5004ab5a3ee2f4f1276b267","variant":"kd06_replay_mean_decay50"},{"checkpoint_sha256":"b4ef9997f3e7d788372e1ead9e361b00e31afc6fd52643b923296c96f1a62bfa","config_hash":"de7f32792b94528906dd0d77ec248e64316a282ca4f6e9e2ca398ca8234ca42f","fold":5,"relative_dir":"runs/seed_2026/kd06_replay_mean_decay50/fold_05/S06","run_spec_sha256":"4cfa207f12a54d8e77705da10147ad36efa3dbb67607325506224f052104c6b2","seed":2026,"selected_epoch":98,"source_session":"S06","stage_marker_sha256":"ede7e01a798709a96793f49e330595538571c0394ac0ba97682630d28a09a60d","targets":["S07"],"validation_marker_sha256":"c74ea70468baa4c84844a82f9544afb9c849089b8a54fa42cd00f6a0ce08c1d6","validation_raw_sha256":"9d6ea72fb4d7f6052022dd45646144f54a390849a42820b473bccfbd097d13d5","variant":"kd06_replay_mean_decay50"}],"validation_review_sha256":"b6dcbf190ccfcdacfc75647096ac44b640edbb9bf497e767cb4d45191ea4597d","validation_sha256":"c029a06200ffb72311e91000b3361eee06b371d704a4e3d16920ee5765c7cabf","versions":{"numpy":"2.4.6","opencv":"5.0.0","pillow":"11.1.0","timm":"1.0.15","torch":"2.5.1+cu121","torchvision":"0.20.1+cu121"}}''')
REFERENCE_ID = hashlib.sha256(json.dumps(REFERENCE, sort_keys=True).encode()).hexdigest()


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha256(path, normalized=False):
    p = Path(path)
    if normalized:
        return hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def write_csv(path, frame):
    path = Path(path);
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    frame.to_csv(tmp, index=False, float_format='%.10g')
    os.replace(tmp, path)


def paths(args):
    root = Path(args.project_root).expanduser().resolve()
    return dict(root=root,
                pst=Path(args.pst_root or root / 'outputs/reviewer_three_seeds_parallel').expanduser().resolve(),
                cst=Path(args.study8_root or root / 'outputs/study8_cst_refinement_v1').expanduser().resolve(),
                cst_test=Path(
                    args.study8_test_root or root / 'outputs/study8_cst_refinement_test_v1').expanduser().resolve(),
                data=Path(args.data_root or root / 'data').expanduser().resolve(),
                output=Path(
                    args.output_dir or root / 'outputs/revision_P08_study8_replay_restricted_margins_v9').expanduser().resolve(),
                previous_v6_cache=Path(
                    args.reuse_v6_dir or root / 'outputs/revision_P08_study8_replay_restricted_margins_v6').expanduser().resolve(),
                previous_v7_cache=(root / 'outputs/revision_P08_study8_replay_restricted_margins_v7').resolve(),
                previous_v8_cache=(root / 'outputs/revision_P08_study8_replay_restricted_margins_v8').resolve(),
                previous_cache=Path(
                    args.reuse_v2_dir or root / 'outputs/revision_P08_study8_replay_restricted_margins_v2').expanduser().resolve(),
                previous_v3_cache=Path(
                    args.reuse_v3_dir or root / 'outputs/revision_P08_study8_replay_restricted_margins_v3').expanduser().resolve(),
                previous_v4_cache=Path(
                    args.reuse_v4_dir or root / 'outputs/revision_P08_study8_replay_restricted_margins_v4').expanduser().resolve(),
                previous_v5_cache=(root / 'outputs/revision_P08_study8_replay_restricted_margins_v5').resolve())


def checkpoint_plan(p):
    plan = [];
    stages = {(x['seed'], x['fold'], x['source_session']): x for x in REFERENCE['study8_stages']}
    for seed in SEEDS:
        for fold in FOLDS:
            for source in STAGES:
                for method in METHODS:
                    stage = stages[seed, fold, source] if method == 'CST' else None
                    if method == 'PST':
                        folder = p[
                                     'pst'] / f'seed_{seed:04d}' / 'pst' / f'train_{source}_val_{source}' / ENCODER / f'fold_{fold:02d}'
                    else:
                        folder = p['cst'] / stage['relative_dir']
                    key = f'{method}/{seed}/{fold}/{source}'
                    plan.append(dict(key=key, method=method, seed=seed, fold=fold, source_session=source,
                                     targets=[t for s, t in PAIRS if s == source],
                                     checkpoint=folder / 'best_checkpoint.pt',
                                     expected_sha256=REFERENCE['checkpoints'][key]['sha256'],
                                     best_epoch=REFERENCE['checkpoints'][key]['epoch'], stage=stage))
    need(len(plan) == 90 and sum(len(r['targets']) for r in plan) == 180, 'Internal plan size changed')
    return plan


def safe_output(p):
    out = p['output']
    for old in (p['pst'], p['cst'], p['cst_test'], p['data'], p['root'] / 'outputs/distillation_two_studies_v3'):
        need(out != old and old not in out.parents and out not in old.parents,
             f'Use a separate analysis output directory, not {old}')
    for old_cache in (p.get('previous_cache'), p.get('previous_v3_cache'), p.get('previous_v4_cache'),
                      p.get('previous_v5_cache'), p.get('previous_v6_cache'), p.get('previous_v7_cache'),
                      p.get('previous_v8_cache'), p['root'] / 'outputs/revision_P08_study8_replay_restricted_margins'):
        if old_cache is not None:
            need(out != old_cache and old_cache not in out.parents and out not in old_cache.parents,
                 f'New analysis output must be separate from the read-only cache: {old_cache}')
    out.mkdir(parents=True, exist_ok=True)


def validate_sources(p):
    for rel, expected in REFERENCE['source_hashes'].items():
        file = p['root'] / rel
        need(file.is_file(), f'Missing original training source: {file}')
        need(sha256(file, normalized=True) == expected,
             f'Source differs from archived experiment: {file}. Restore the archived version before inference.')
    base = p['root'] / 'run_distillation_two_studies.py'
    need(base.is_file(), f'Missing original inference engine: {base}')
    import re
    source = base.read_text(encoding='utf-8').replace('\r\n', '\n')
    source = re.sub(r'(?ms)^# =+ EDITABLE PYCHARM SETTINGS =+.*?^# =+ END EDITABLE PYCHARM SETTINGS =+',
                    '# SETTINGS ARE CAPTURED IN THE EXPERIMENT MANIFEST', source)
    need(hashlib.sha256(source.encode()).hexdigest() == REFERENCE['base_code_hash'],
         'Original Study 8 inference engine changed')
    print('[PASS] Exact archived model/evaluation sources and inference engine', flush=True)


def validate_dataset(p):
    manifest = p['cst'] / 'dataset_manifest.csv'
    need(manifest.is_file(), f'Missing Study 8 dataset manifest: {manifest}')
    need(sha256(manifest) == REFERENCE['dataset_manifest_sha256'],
         'Study 8 dataset manifest differs from the archived run. Do not mix in the older or corrected dataset.')
    with manifest.open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    expected = {r['path']: r for r in rows}
    need(len(rows) == len(expected) == REFERENCE['dataset_images'],
         'Unexpected dataset manifest size or duplicate paths')
    actual = set()
    for session in SESSIONS:
        for split in ('pool', 'support'):
            folder = p['data'] / session / split
            need(folder.is_dir(), f'Missing dataset directory {folder}')
            actual.update(f.relative_to(p['data']).as_posix() for f in folder.rglob('*')
                          if f.is_file() and f.suffix.lower() in IMAGE_SUFFIXES)
    need(actual == set(expected),
         f'Dataset paths differ: missing={sorted(set(expected) - actual)[:5]}, extra={sorted(actual - set(expected))[:5]}')
    for i, (rel, r) in enumerate(expected.items(), 1):
        f = p['data'] / rel
        need(f.stat().st_size == int(r['size']) and sha256(f) == r['sha256'], f'Dataset bytes changed: {f}')
        if i % 5000 == 0: print(f'[DATA AUDIT] {i}/{len(expected)}', flush=True)
    print(f'[PASS] {len(rows):,} exact dataset image files', flush=True)
    # Audit exact duplicate bytes between pool/support in the historical data.
    # This documents the known limitation; it NEVER removes files or changes test inputs.
    from collections import defaultdict
    group = defaultdict(lambda: {'pool': [], 'support': []})
    for r in rows:
        session, split, *_ = Path(r['path']).parts
        group[(session, r['sha256'])][split].append(r['path'])
    overlap = []
    for (session, digest), splits in sorted(group.items()):
        if splits['pool'] and splits['support']:
            for pool in sorted(splits['pool']):
                for support in sorted(splits['support']):
                    overlap.append(dict(session=session, sha256=digest, pool_path=pool, support_path=support))
    if p['output'].is_dir():
        import pandas as pd
        write_csv(p['output'] / 'archived_pool_support_byte_overlap.csv',
                  pd.DataFrame(overlap, columns=['session', 'sha256', 'pool_path', 'support_path']))
    print(
        f'[DATA LIMITATION] {len(overlap)} same-session pool/support exact-byte matching path pairs; no data modified.',
        flush=True)


def obj_hash(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False, default=str).encode()).hexdigest()


def audit(p, plan, include_checkpoints=True):
    validate_sources(p);
    validate_dataset(p)
    for rel, key in [('experiment_design.json', 'design_sha256'),
                     ('reports/strict_validation_raw.csv', 'validation_sha256'),
                     ('reports/validation_review.json', 'validation_review_sha256')]:
        need(sha256(p['cst'] / rel) == REFERENCE[key], f'Archived Study 8 metadata changed: {rel}')
    # The canonical Study 8 JSON hash is checked by matching identity roles too.
    need(read_json(p['cst'] / 'identity_roles.json') == REFERENCE['roles'], 'Study 8 fold assignments changed')
    if include_checkpoints:
        missing = [str(x['checkpoint']) for x in plan if not x['checkpoint'].is_file()]
        need(not missing, 'Missing final checkpoints:\n' + '\n'.join(missing[:20]) + f'\nTotal missing: {len(missing)}')
        for i, row in enumerate(plan, 1):
            need(sha256(row['checkpoint']) == row['expected_sha256'], f'Checkpoint hash mismatch: {row["checkpoint"]}')
            if row['method'] == 'CST':
                folder = row['checkpoint'].parent;
                stage = row['stage']
                for name, key in [('run_spec.json', 'run_spec_sha256'), ('stage_complete.json', 'stage_marker_sha256'),
                                  ('validation/native/complete.json', 'validation_marker_sha256'),
                                  ('validation/native/raw.csv', 'validation_raw_sha256')]:
                    need(sha256(folder / name) == stage[key], f'Archived stage metadata changed: {folder / name}')
            if i % 15 == 0: print(f'[WEIGHTS AUDIT] {i}/{len(plan)}', flush=True)
        print(
            f'[PASS] All {len(plan)} frozen checkpoint hashes and {sum(r["method"] == "CST" for r in plan)} selected Study 8 stage metadata records',
            flush=True)


def init_runtime(args, p):
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = str(REFERENCE['settings']['threads'])
    for path in (p['root'], p['root'] / 'src'):
        if str(path) not in sys.path: sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location('_p08_original_base', p['root'] / 'run_distillation_two_studies.py')
    need(spec is not None and spec.loader is not None, 'Cannot import archived inference engine')
    B = importlib.util.module_from_spec(spec);
    sys.modules[spec.name] = B;
    spec.loader.exec_module(B)
    need(B.own_code_hash() == REFERENCE['base_code_hash'], 'Imported inference engine changed')
    settings = dict(REFERENCE['settings'])
    settings.update(root=str(p['root']), out=str(p['output']), data_root=str(p['data']), device=args.device,
                    seeds=list(SEEDS), folds=list(FOLDS), eval_workers=0)
    R = B.init_runtime(settings)
    need(Path(R.__file__).resolve() == (p['root'] / 'run_reviewer_three_seeds.py').resolve(), 'Wrong imported runner')
    need(R.ROLES == REFERENCE['roles'] and len(R.IDS) == 311, 'Identity assignments differ from archived folds')
    need(R.FAST_S8 == REFERENCE['fast_s8'], 'S8 execution setting differs')
    import timm, torchvision, numpy, PIL, cv2
    versions = dict(torch=R.TORCH.__version__, timm=timm.__version__, torchvision=torchvision.__version__,
                    numpy=numpy.__version__, pillow=PIL.__version__, opencv=cv2.__version__)
    need(versions == REFERENCE['versions'],
         f'Runtime package versions differ: {versions}. Restore the archived CUDA environment.')
    need(R.DEVICE_OBJ.type == 'cuda', 'The original native AMP evaluation requires CUDA')
    gpu = R.TORCH.cuda.get_device_name(R.DEVICE_OBJ)
    need(gpu == REFERENCE['device_name'], f'GPU type differs: {gpu}. Use original {REFERENCE["device_name"]}.')
    return B, R


def check_eval_config(cfg, method):
    need(cfg.img_size == 128 and cfg.emb_dim == 512 and cfg.gallery_images_per_identity == 5 and cfg.top_k == 5
         and cfg.gallery_split == 'pool' and cfg.query_split == 'support' and cfg.test_gallery_scope == 'full'
         and (method != 'CST' or cfg.batch_size == 128) and cfg.batch_size > 0 and cfg.num_workers_eval == 0 and bool(
        cfg.amp),
         'Unexpected retrieval configuration: do not silently change inference settings')


def load_model(B, R, row, p, args):
    method = row['method'];
    fold = row['fold'];
    seed = row['seed'];
    source = row['source_session']
    roles = R.ROLES[str(fold)];
    cp = row['checkpoint']
    # Trusted research checkpoint only; audit has already verified SHA-256.
    if method == 'CST':
        spec = read_json(cp.parent / 'run_spec.json');
        stage = row['stage']
        need(obj_hash(spec['config']) == stage['config_hash'], 'Study 8 archived configuration hash mismatch')
        cfg = R.cfg_from(R.CST.Config, spec['config'])
        need(obj_hash(asdict(cfg)) == stage['config_hash'], 'Study 8 config reconstruction differs')
        check_eval_config(cfg, method)
        need(cfg.encoder_variant == ENCODER, 'Wrong Study 8 encoder')
        model, ck = B.load_model(R, cp, cfg, seed, fold, source)
        need(int(ck['epoch']) == row['best_epoch'], 'Wrong selected CST epoch')
        eval_cfg = R.cfg_from(R.CST.Config, spec['config'], data_root=str(p['data']))
        del ck
        return model, R.BASE, eval_cfg
    with B.preserved_rng(R):
        ck = B.trust_load(R, cp);
        c = ck['config']
        need(int(c['seed']) == seed and int(ck['epoch']) == row['best_epoch'], 'PST seed/selected epoch mismatch')
        need({r: sorted(map(str, ck[r + '_identities'])) for r in ('train', 'validation', 'test')} == roles,
             'PST checkpoint roles changed')
        need(ck['train_identity_to_label'] == {x: i for i, x in enumerate(sorted(roles['train']))},
             'PST label map changed')
        need(c['source_session'] == source, 'Wrong PST source session')
        cfg = R.cfg_from(R.PST.Config, c, data_root=str(p['data']), num_workers_eval=0)
        check_eval_config(cfg, method)
        model = R.architecture(ENCODER, len(roles['train']), cfg.emb_dim, False, 'PST', R.FAST_S8)
        model.load_state_dict(ck['model'], strict=True);
        model = model.to(R.DEVICE_OBJ).eval()
        del ck
    return model, R.PST, cfg


def runtime_state(R):
    t = R.TORCH
    return dict(torch=t.__version__, cuda=t.version.cuda, cudnn=t.backends.cudnn.version(),
                gpu=t.cuda.get_device_name(R.DEVICE_OBJ), benchmark=bool(t.backends.cudnn.benchmark),
                cudnn_deterministic=bool(t.backends.cudnn.deterministic),
                cudnn_tf32=bool(t.backends.cudnn.allow_tf32), matmul_tf32=bool(t.backends.cuda.matmul.allow_tf32),
                matmul_precision=t.get_float32_matmul_precision(),
                deterministic_algorithms=t.are_deterministic_algorithms_enabled(), threads=t.get_num_threads())


@contextlib.contextmanager
def evaluation_runtime(B, R, row, benchmark=False):
    # The archived *training* path calls BASE.set_seed(seed+fold), enabling benchmark.
    # The old standalone test path did not call it. For fair new test comparisons,
    # all five freshly evaluated methods use a fixed benchmark-off native AMP path.
    t = R.TORCH;
    before = t.backends.cudnn.benchmark
    old_hashseed = os.environ.get('PYTHONHASHSEED')
    try:
        with B.preserved_rng(R):
            R.BASE.set_seed(int(row['seed']) + int(row['fold']))
            t.backends.cudnn.benchmark = bool(benchmark)
            yield
    finally:
        t.backends.cudnn.benchmark = before
        if old_hashseed is None:
            os.environ.pop('PYTHONHASHSEED', None)
        else:
            os.environ['PYTHONHASHSEED'] = old_hashseed


def relative_image(path, data_root):
    p = Path(path).absolute()
    # Do not resolve symlinks at the individual-file level: the manifest names
    # are logical paths within the dataset.
    try:
        return p.relative_to(data_root).as_posix()
    except ValueError:
        raise RuntimeError(f'Image is outside the configured dataset: {path}')


def verify_embedding_set(e, ids, session, split, data_root):
    labels = list(map(str, e.identities))
    need(Counter(labels) == Counter({x: 5 for x in ids}), 'Expected five images per requested identity')
    names = [relative_image(x, data_root) for x in e.paths]
    need(len(names) == len(set(names)) == len(labels), 'Duplicate/missing image paths')
    for name, identity in zip(names, labels):
        need(Path(name).parts[:3] == (session, split, identity), 'Incorrect session/split/identity path ' + name)
    return names


def ap5_from_ranked_ids(ranked, identity):
    # Exactly five relevant gallery images per identity; AP@5 = AP@R.
    need(len(ranked) == 5, 'Expected five ranked gallery images')
    hits = 0;
    total = 0.0
    for k, x in enumerate(ranked, 1):
        if x == identity:
            hits += 1;
            total += hits / k
    return total / 5.0


def archive_status(errors, n_images, n_fish):
    # Preserve the original thresholds, without choosing a new one from test data.
    exact = all(abs(v) <= 1e-6 for v in errors.values())
    bounded = True
    for k, delta in errors.items():
        if k in ('image_mapr', 'mean_true_vs_impostor_margin'):
            bounded &= abs(delta) <= .002 + 1e-10
        else:
            n = n_images if k in ('image_rank1', 'rank1_single_query_individual_gallery',
                                  'rank1_single_query_centroid_gallery') else n_fish
            count = delta * n
            bounded &= abs(count - round(count)) <= 1e-6 and abs(count) <= 1 + 1e-6
    return 'EXACT_AGGREGATES' if exact else ('BOUNDED_DIAGNOSTIC' if bounded else 'OUTSIDE_BOUND')


def score_rows(api, g, q, meta, gpaths, qpaths):
    """Keep the manuscript retrieval scores and the August diagnostic distinct.

    identity_margin: native five-frame score-fusion margin (F).
    centroid_margin: August normalized-query-centroid cosine margin (M).
    image_margin: individual-image margin. All use the same frozen embeddings.
    Retrieval decisions and top-ranked actual ROI paths remain native.
    """
    import torch
    import torch.nn.functional as F
    a = F.normalize(q.embeddings.float(), dim=1);
    b = F.normalize(g.embeddings.float(), dim=1)
    # Use the API-specific gallery prototype construction as in evaluate_reid.
    centers, cids = api.build_prototypes(g);
    cids = list(map(str, cids))
    qids = list(map(str, q.identities));
    gids = list(map(str, g.identities))
    need(bool(torch.isfinite(centers).all()) and bool(
        torch.allclose(torch.linalg.vector_norm(centers, dim=1), torch.ones(len(cids), device=centers.device),
                       atol=2e-6, rtol=0)), 'Expected unit gallery centroids from original evaluator')
    sim = a @ b.T;
    ps = a @ centers.T
    need(bool(torch.isfinite(sim).all()) and bool(torch.isfinite(ps).all()), 'Non-finite score matrix')
    image_order = sim.argsort(dim=1, descending=True)
    id_rows = [];
    image_rows = []
    gallery_members = {k: [i for i, x in enumerate(gids) if x == k] for k in cids}
    query_members = {k: [i for i, x in enumerate(qids) if x == k] for k in sorted(set(qids))}
    for identity, indices in query_members.items():
        k = cids.index(identity);
        scores = ps[indices].mean(dim=0)
        order = scores.argsort(descending=True).tolist();
        wrong = next(j for j in order if j != k);
        top = order[0]
        margin = float(scores[k] - scores[wrong])
        # Original August definition: normalize the mean of the five unit query
        # vectors, then compare against the normalized gallery centroids. Do not
        # normalize across seeds or folds, and do not replace the native scores.
        qmean = a[indices].mean(dim=0)
        qnorm = float(torch.linalg.vector_norm(qmean))
        need(math.isfinite(qnorm) and MARGIN_EPS < qnorm <= 1.000002,
             'Undefined or invalid query centroid norm: ' + identity)
        centroid_scores = (qmean / qnorm) @ centers.T
        need(bool(torch.isfinite(centroid_scores).all()), 'Nonfinite centroid similarity')
        centroid_neg = centroid_scores.clone();
        centroid_neg[k] = -float('inf')
        centroid_wrong = int(centroid_neg.argmax());
        centroid_top = int(centroid_scores.argmax())
        cmargin = float(centroid_scores[k] - centroid_scores[centroid_wrong])
        need(abs(cmargin * qnorm - margin) <= 2e-6, 'Centroid/fused margin equivalence failed')
        # Ranking is mathematically unchanged by a positive common factor.
        # Floating-point ties can swap identities; record rather than override
        # the manuscript's actual score-fused decision.
        need(abs(float(centroid_scores[centroid_top] - centroid_scores[top])) * qnorm <= 2e-6,
             'Unexpected centroid rank discrepancy')
        extra = dict(centroid_margin=cmargin, query_centroid_norm=qnorm,
                     centroid_true_score=float(centroid_scores[k]),
                     centroid_impostor_score=float(centroid_scores[centroid_wrong]),
                     centroid_nearest_impostor_identity=cids[centroid_wrong],
                     centroid_predicted_identity=cids[centroid_top],
                     centroid_top1_agrees_native=int(centroid_top == top))
        id_rows.append(dict(**meta, identity=identity, n_query_frames=len(indices), n_gallery_identities=len(cids),
                            true_score=float(scores[k]), nearest_impostor_score=float(scores[wrong]),
                            identity_margin=margin, **extra, nearest_impostor_identity=cids[wrong],
                            predicted_identity=cids[top], rank1_correct=int(top == k), true_rank=order.index(k) + 1,
                            query_paths=json.dumps([qpaths[i] for i in indices]),
                            predicted_gallery_paths=json.dumps([gpaths[i] for i in gallery_members[cids[top]]])))
        for i in indices:
            order_img = image_order[i].tolist();
            best = order_img[0]
            pos = next(j for j in order_img if gids[j] == identity)
            neg = next(j for j in order_img if gids[j] != identity)
            image_rows.append(dict(**meta, identity=identity, query_path=qpaths[i],
                                   top1_identity=gids[best], top1_gallery_path=gpaths[best],
                                   top1_score=float(sim[i, best]), image_rank1_correct=int(gids[best] == identity),
                                   best_true_gallery_path=gpaths[pos], best_true_score=float(sim[i, pos]),
                                   best_impostor_gallery_path=gpaths[neg], best_impostor_identity=gids[neg],
                                   best_impostor_score=float(sim[i, neg]),
                                   image_margin=float(sim[i, pos] - sim[i, neg]),
                                   identity_margin=margin, centroid_margin=cmargin, query_centroid_norm=qnorm,
                                   image_ap5=ap5_from_ranked_ids([gids[j] for j in order_img[:5]], identity),
                                   top5_gallery_identities=json.dumps([gids[j] for j in order_img[:5]])))
    return id_rows, image_rows


def check_reproduction(R, api, cfg, g, q, row, target, ids, ims, args, p):
    metrics, qr, ir = R.metric(api, cfg, g, q, row['fold'], row['source_session'], target, 'test')
    m = {**metrics, **R.factorial(api, g, q, metrics, R.ROLES[str(row['fold'])])}
    expected = REFERENCE['metrics'][row['key'] + '/' + target]
    need(set(expected) <= set(m), f'Original evaluator lacks required metrics: {set(expected) - set(m)}')
    errors = {k: float(m[k]) - v for k, v in expected.items()}
    need(all(math.isfinite(x) for x in errors.values()), 'Nonfinite reproduction metric')
    # Independent same-inference check against the original evaluator, including predictions.
    ref_ids = {str(r['true_identity']): str(r['mean_score_prediction']) for r in ir}
    need(ref_ids == {r['identity']: r['predicted_identity'] for r in ids}, 'Score-fusion prediction mismatch')
    ref_images = {relative_image(r['query_path'], Path(cfg.data_root)): str(r['image_top1_identity']) for r in qr}
    need(ref_images == {r['query_path']: r['top1_identity'] for r in ims}, 'Image retrieval prediction mismatch')
    need(abs(sum(r['rank1_correct'] for r in ids) / len(ids) - m['mean_score_rank1']) < 1e-8, 'Fused Rank-1 mismatch')
    need(abs(sum(r['image_margin'] for r in ims) / len(ims) - m['mean_true_vs_impostor_margin']) < 1e-6,
         'Image margin reproduction mismatch')
    # Verify per-query AP, not merely aggregate rank-1. Same-inference
    # inconsistencies remain fatal in EVERY mode. Archive differences are a
    # separate reproducibility question, not proof of an invalid checkpoint.
    ap_by_query = {relative_image(r['query_path'], Path(cfg.data_root)): float(r['image_ap5']) for r in qr}
    need(len(ap_by_query) == len(ims) and set(ap_by_query) == {r['query_path'] for r in ims},
         'AP query coverage mismatch')
    need(all(abs(r['image_ap5'] - ap_by_query[r['query_path']]) < 1e-6 for r in ims),
         'Independent per-query AP@5 mismatch')
    need(abs(sum(r['image_ap5'] for r in ims) / len(ims) - float(m['image_mapr'])) < 1e-6, 'Independent mAP@5 mismatch')
    status = archive_status(errors, len(ims), len(ids))
    bounded = status != 'OUTSIDE_BOUND'
    exact = status == 'EXACT_AGGREGATES'
    if not (exact or (bounded and args.allow_bounded_reproduction) or args.collect_archive_drift):
        raise RuntimeError(f'{status}: archived metric reproduction differs for {row["key"]}/{target}: {errors}. '
                           'Use --collect-archive-drift in a NEW output directory to collect diagnostics without approving out-of-bound results.')
    if status == 'OUTSIDE_BOUND':
        print(f'[REVIEW REQUIRED] {row["key"]}/{target}: {errors}', flush=True)
    role_map = {i: r for r in ('train', 'validation', 'test') for i in R.ROLES[str(row['fold'])][r]}
    for r in ids: r['predicted_gallery_role'] = role_map[r['predicted_identity']]
    for r in ims: r['top1_gallery_role'] = role_map[r['top1_identity']]
    # When the original V3 detailed archive is present, also verify exact archived
    # identities for every query and every score-fused prediction. Otherwise the
    # embedded final per-seed/fold metrics are still independently checked.
    detail_status = 'NOT_AVAILABLE' if row['method'] == 'CST' else 'PST_AGGREGATE_REFERENCE'
    qdiff = idiff = apdiff_count = None
    max_apdiff = None
    if row['method'] == 'CST':
        stage = row['stage'];
        folder = p['cst_test'] / 'evaluations' / stage['relative_dir'].removeprefix('runs/')
        marker = folder / 'complete.json'
        if marker.is_file():
            lock = p['cst_test'] / 'selection_lock.json';
            need(lock.is_file(), 'Study 8 detailed test archive missing selection lock')
            need(read_json(lock) == REFERENCE['historical_selection'], 'Historical Study 8 selection lock differs')
            record = read_json(marker);
            k = record['key']
            need(k['lock_sha256'] == sha256(lock) and k['reference_id'] == REFERENCE['study8_reference_id']
                 and k['checkpoint_sha256'] == row['expected_sha256'] and k['variant'] == ADOPTED_CST
                 and int(k['seed']) == row['seed'] and int(k['fold']) == row['fold'] and k['source_session'] == row[
                     'source_session']
                 and k['protocol'] == REFERENCE['study8_protocol'] and k['scope'] == 'full_test',
                 'Wrong detailed Study 8 test cache')
            need(set(record['files']) == {'raw.csv', 'query_results.csv', 'identity_results.csv'},
                 'Incomplete Study 8 test cache')
            for name, digest in record['files'].items(): need(sha256(folder / name) == digest,
                                                              f'Archived test file changed: {folder / name}')
            detail_status = 'CST_HASH_VERIFIED'
    else:
        # Historical runners may use the selected_pst or matched_pst_encoder
        # alias instead of the architecture name. Accept only the exact frozen
        # checkpoint and raw row, not whichever directory looks closest.
        for tag in (ENCODER, 'selected_pst', 'matched_pst_encoder', 'pst_matched'):
            folder = p[
                         'pst'] / 'locked_test_details' / 'PST' / tag / f'seed_{row["seed"]:04d}' / f'fold_{row["fold"]:02d}' / \
                     row['source_session']
            marker = folder / 'complete.json'
            if not marker.is_file(): continue
            record = read_json(marker);
            k = record.get('key', {})
            if not (k.get('checkpoint_sha256') == row['expected_sha256'] and k.get('encoder') == ENCODER and k.get(
                    'variant') == tag
                    and int(k.get('seed', -1)) == row['seed'] and int(k.get('fold', -1)) == row['fold'] and k.get(
                        'source') == row['source_session']
                    and k.get('phase') == 'test' and k.get('scope') == ['full_test']):
                detail_status = 'PST_CANDIDATE_METADATA_DIFFERS';
                continue
            need(sha256(folder / 'raw.csv') == record['raw_sha256'], 'Archived PST raw.csv hash changed')
            with (folder / 'raw.csv').open(newline='', encoding='utf-8-sig') as f:
                old = [x for x in csv.DictReader(f) if x['query_session'] == target]
            if len(old) != 1 or not all(k in old[0] and abs(float(old[0][k]) - v) <= 1e-6 for k, v in expected.items()):
                detail_status = 'PST_CANDIDATE_RAW_NOT_FROZEN_REFERENCE';
                continue
            # Original PST marker covers raw.csv, not detailed query/identity CSVs.
            if (folder / 'query_results.csv').is_file() and (folder / 'identity_results.csv').is_file():
                detail_status = 'PST_RAW_HASH_VERIFIED_DETAILS_AGGREGATE_CHECKED';
                break
            detail_status = 'PST_RAW_HASH_VERIFIED_DETAILS_MISSING'
    if detail_status in ('CST_HASH_VERIFIED', 'PST_RAW_HASH_VERIFIED_DETAILS_AGGREGATE_CHECKED'):
        with (folder / 'query_results.csv').open(newline='', encoding='utf-8-sig') as f:
            aq = [x for x in csv.DictReader(f) if x['query_session'] == target]
        with (folder / 'identity_results.csv').open(newline='', encoding='utf-8-sig') as f:
            ai = [x for x in csv.DictReader(f) if x['query_session'] == target]

        def logical(path):
            return '/'.join(Path(path).parts[-4:])

        archived_q = {logical(r['query_path']): str(r['image_top1_identity']) for r in aq}
        archived_i = {str(r['true_identity']): str(r['mean_score_prediction']) for r in ai}
        archived_ap = {logical(r['query_path']): float(r['image_ap5']) for r in aq}
        need(len(aq) == len(archived_q) == len(ref_images) and len(ai) == len(archived_i) == len(ref_ids),
             'Archived detailed coverage mismatch')
        need(set(archived_q) == set(ref_images) and set(archived_i) == set(ref_ids),
             'Archived query paths/identity sets changed')
        truth = {r['query_path']: r['identity'] for r in ims}
        need(all(str(r['true_identity']) == truth[logical(r['query_path'])] for r in aq),
             'Archived query labels changed')
        need(all(math.isfinite(v) and 0 <= v <= 1 for v in archived_ap.values()), 'Invalid archived AP')
        need(abs(sum(archived_ap.values()) / len(archived_ap) - expected['image_mapr']) < 1e-6,
             'Archived detailed AP disagrees with frozen reference')
        need(abs(sum(archived_q[k] == truth[k] for k in truth) / len(truth) - expected['image_rank1']) < 1e-6,
             'Archived detailed Rank-1 disagrees with frozen reference')
        need(abs(sum(k == v for k, v in archived_i.items()) / len(archived_i) - expected['mean_score_rank1']) < 1e-6,
             'Archived detailed fused Rank-1 disagrees with frozen reference')
        qdiff = sum(archived_q[k] != ref_images[k] for k in ref_images);
        idiff = sum(archived_i[k] != ref_ids[k] for k in ref_ids)
        ap_deltas = {k: ap_by_query[k] - archived_ap[k] for k in archived_ap}
        apdiff_count = sum(abs(v) > 1e-6 for v in ap_deltas.values());
        max_apdiff = max(map(abs, ap_deltas.values()))
        for r in ims:
            k = r['query_path'];
            r.update(archived_image_ap5=archived_ap[k], delta_image_ap5=ap_deltas[k],
                     archived_top1_identity=archived_q[k])
        for r in ids: r['archived_predicted_identity'] = archived_i[r['identity']]
        detail_status += f'|image_decisions_changed={qdiff}|fused_decisions_changed={idiff}|AP_queries_changed={apdiff_count}'
        if row['method'] == 'CST' and (qdiff or idiff or apdiff_count):
            need(args.collect_archive_drift or (args.allow_bounded_reproduction and bounded),
                 f'Archived CST details differ: {detail_status}')
    return dict(method=row['method'], seed=row['seed'], fold=row['fold'], source_session=row['source_session'],
                query_session=target, checkpoint_sha256=row['expected_sha256'], best_epoch=row['best_epoch'],
                eval_batch_size=int(cfg.batch_size), eval_amp=bool(cfg.amp),
                reproduction_status=status, archived_detail_status=detail_status,
                archived_image_decisions_changed=qdiff, archived_fused_decisions_changed=idiff,
                archived_ap_queries_changed=apdiff_count, max_abs_per_query_ap_delta=max_apdiff,
                archive_review_required=(status == 'OUTSIDE_BOUND' or (
                            row['method'] == 'CST' and bool(qdiff or idiff or apdiff_count))),
                **{f'recomputed_{k}': float(m[k]) for k in expected},
                **{f'archived_{k}': v for k, v in expected.items()},
                **{f'delta_{k}': v for k, v in errors.items()})


def cache_dir(p, row):
    return p['output'] / 'per_checkpoint' / row['method'] / f'seed_{row["seed"]:04d}' / f'fold_{row["fold"]:02d}' / row[
        'source_session']


def cache_valid(folder, row, runtime=None):
    marker = folder / 'complete.json'
    if not marker.is_file(): return False
    m = read_json(marker)
    need(m['reference_id'] == REFERENCE_ID and m['checkpoint_sha256'] == row['expected_sha256'] and m['key'] == row[
        'key'],
         f'Existing analysis cache incompatible: {folder}; use a fresh --output-dir')
    if runtime is not None:
        need(m['runtime'] == runtime, f'Runtime or script changed for {folder}; use a fresh --output-dir')
    for name, h in m['files'].items(): need(sha256(folder / name) == h, f'Analysis cache corrupted: {folder / name}')
    return True


def evaluate_checkpoint(B, R, p, args, row, runtime):
    import pandas as pd
    folder = cache_dir(p, row)
    if cache_valid(folder, row, runtime):
        print('[RESUME]', row['key'], flush=True);
        return
    folder.mkdir(parents=True, exist_ok=True)
    roles = R.ROLES[str(row['fold'])];
    identities = [];
    images = [];
    audits = []
    with evaluation_runtime(B, R, row, benchmark=False):
        if row.get('initial_teacher') and row['best_epoch'] is None:
            ck = B.trust_load(R, row['checkpoint']);
            row['best_epoch'] = int(ck['epoch']);
            del ck
        reproduce = check_initial_reproduction if row.get('initial_teacher') else check_reproduction
        model, api, cfg = load_model(B, R, row, p, args)
        with B.preserved_rng(R), R.TORCH.inference_mode():
            g = R.embedding(api, cfg, model, row['source_session'], 'pool', R.IDS, True)
            gp = verify_embedding_set(g, R.IDS, row['source_session'], 'pool', p['data'])
            gallery_hash = hashlib.sha256('\n'.join(sorted(gp)).encode()).hexdigest()
            for target in row['targets']:
                q = R.embedding(api, cfg, model, target, 'support', roles['test'])
                qp = verify_embedding_set(q, roles['test'], target, 'support', p['data'])
                meta = dict(method=row['method'], seed=row['seed'], fold=row['fold'],
                            source_session=row['source_session'],
                            query_session=target, gap_days=DAYS[target] - DAYS[row['source_session']],
                            best_epoch=row['best_epoch'],
                            gallery_path_hash=gallery_hash,
                            query_path_hash=hashlib.sha256('\n'.join(sorted(qp)).encode()).hexdigest())
                ir, qr = score_rows(api, g, q, meta, gp, qp)
                ar = reproduce(R, api, cfg, g, q, row, target, ir, qr, args, p)
                ar['repeat_status'] = 'NOT_REQUIRED'
                if ar['archive_review_required'] and args.collect_archive_drift:
                    # No tuning / benchmark switch. Re-run BOTH gallery and query
                    # with exactly the same weights, batch size, AMP, and runtime.
                    g2 = R.embedding(api, cfg, model, row['source_session'], 'pool', R.IDS, True)
                    q2 = R.embedding(api, cfg, model, target, 'support', roles['test'])
                    gp2 = verify_embedding_set(g2, R.IDS, row['source_session'], 'pool', p['data'])
                    qp2 = verify_embedding_set(q2, roles['test'], target, 'support', p['data'])
                    need(gp2 == gp and qp2 == qp, 'Repeat inference path order changed')
                    ir2, qr2 = score_rows(api, g2, q2, meta, gp2, qp2)
                    ar2 = reproduce(R, api, cfg, g2, q2, row, target, ir2, qr2, args, p)
                    exact_decisions = all(
                        x['predicted_identity'] == y['predicted_identity'] for x, y in zip(ir, ir2)) and all(
                        x['top1_identity'] == y['top1_identity'] and x['top1_gallery_path'] == y[
                            'top1_gallery_path'] and x['top5_gallery_identities'] == y['top5_gallery_identities'] for
                        x, y in zip(qr, qr2))
                    d_id = max(abs(x['identity_margin'] - y['identity_margin']) for x, y in zip(ir, ir2))
                    d_centroid = max(abs(x['centroid_margin'] - y['centroid_margin']) for x, y in zip(ir, ir2))
                    d_im = max(abs(x['image_margin'] - y['image_margin']) for x, y in zip(qr, qr2))
                    d_metric = max(abs(ar[k] - ar2[k]) for k in ar if k.startswith('recomputed_'))
                    ar.update(repeat_status=('SAME_RUNTIME_MATCH' if exact_decisions and max(d_id, d_centroid, d_im,
                                                                                             d_metric) <= 1e-6 else 'SAME_RUNTIME_DIFFERENCE'),
                              repeat_max_abs_identity_margin_delta=d_id,
                              repeat_max_abs_centroid_margin_delta=d_centroid, repeat_max_abs_image_margin_delta=d_im,
                              repeat_max_abs_metric_delta=d_metric)
                    print(f'[REPEAT] {ar["repeat_status"]}: {row["key"]}/{target}, max metric delta={d_metric:.8g}',
                          flush=True)
                    del g2, q2, ir2, qr2, ar2
                identities.extend(ir);
                images.extend(qr);
                audits.append(ar)
                ar.update(mean_centroid_margin=sum(x['centroid_margin'] for x in ir) / len(ir),
                          mean_query_centroid_norm=sum(x['query_centroid_norm'] for x in ir) / len(ir),
                          centroid_native_top1_tie_disagreements=sum(1 - x['centroid_top1_agrees_native'] for x in ir))
                log_label = 'REVIEW METRICS' if ar['archive_review_required'] else 'PASS METRICS'
                print(
                    f'[{log_label}] {row["key"]}->{target} | {ar["reproduction_status"]} | fused R1={100 * ar["recomputed_mean_score_rank1"]:.3f}% | M={ar["mean_centroid_margin"]:.5f} | F={sum(x["identity_margin"] for x in ir) / len(ir):.5f}',
                    flush=True)
    write_csv(folder / 'identity_margins.csv', pd.DataFrame(identities))
    write_csv(folder / 'image_margins_and_matches.csv', pd.DataFrame(images))
    write_csv(folder / 'metric_reproduction.csv', pd.DataFrame(audits))
    files = ['identity_margins.csv', 'image_margins_and_matches.csv', 'metric_reproduction.csv']
    write_json(folder / 'complete.json',
               dict(key=row['key'], reference_id=REFERENCE_ID, checkpoint_sha256=row['expected_sha256'],
                    runtime=runtime,
                    files={x: sha256(folder / x) for x in files}))
    del model, g, q;
    gc.collect()
    R.TORCH.cuda.empty_cache()


def cache_runtime_signature(runtime):
    return {k: v for k, v in runtime.items() if k != 'script_sha256'}


def checked_cache(folder, row, expected_script, runtime=None):
    # Strict validation applies to every reused cache. An old cache that fails
    # this function is NOT used; the caller can recompute it in the new output.
    if not (folder / 'complete.json').is_file(): return None
    marker = read_json(folder / 'complete.json');
    actual = marker['runtime']
    need(set(marker['files']) == {'identity_margins.csv', 'image_margins_and_matches.csv', 'metric_reproduction.csv'},
         f'Incomplete cache file manifest: {folder}')
    need(cache_valid(folder, row), 'Cache unexpectedly disappeared')
    accepted = {expected_script} if isinstance(expected_script, str) else set(expected_script)
    recorded = actual.get('script_sha256')
    need(actual.get('protocol') == PROTOCOL,
         f'Numerical protocol mismatch: cached={actual.get("protocol")!r}; required={PROTOCOL!r}')
    need(recorded in accepted,
         f'Unverified V6 script SHA-256: {recorded}; use a fresh output directory for changed code')
    for name in ('identity_margins.csv', 'image_margins_and_matches.csv'):
        with (folder / name).open(newline='', encoding='utf-8-sig') as f:
            fields = next(csv.reader(f), [])
        need({'identity_margin', 'centroid_margin', 'query_centroid_norm'} <= set(fields),
             'Missing V6 dual-margin fields: ' + str(folder / name))
    if runtime is not None:
        old = cache_runtime_signature(actual);
        new = cache_runtime_signature(runtime)
        different = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        need(not different, f'Cache runtime/archive-policy mismatch in {different}: '
             + str({k: {'cached': old.get(k), 'required': new.get(k)} for k in different}))
    # A full checkpoint cache may supply one adjacent stage, but may not
    # substitute for targets that were not evaluated.
    with (folder / 'metric_reproduction.csv').open(newline='', encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    for t in row['targets']:
        matched = [r for r in rows if r.get('query_session') == t]
        need(len(matched) == 1, f'Missing or duplicate target {t} in metric reproduction cache')
        record = matched[0]
        need(record.get('method') == row['method'] and int(record['seed']) == row['seed']
             and int(record['fold']) == row['fold'] and record['source_session'] == row['source_session']
             and record.get('checkpoint_sha256') == row['expected_sha256'],
             f'Incorrect metric-cache provenance for target {t}')
        need(record.get('archive_review_required', '').lower() in ('true', 'false'),
             f'Missing archive-review status for target {t}')
    return folder, marker


# Prior versions have identical inference, dual-margin and archive-audit logic.
# These are exact delivered source fingerprints (LF or CRLF), not arbitrary hashes.
VERIFIED_V6_V8_SHA256 = ('5bac96b4c0e48180bfc223973ac1c3cf45db638c039d04ba95a4068f19baca82',
                         '7d8367a53f25d9b63fcc811de1a93f5b2f396aa0bd38c48edb29d4ee7e200af5',
                         '7df39bd53d7f95faa1fcf5ea9eb3c26e965fe6034c35ef0c1fc4c8293ed860fe',
                         'aeb81ae3bb8105523fff1b52c97eb5aedf56c45a88d129d89e87dcfc231a0c3a',
                         'cabc49cc5e817bb5576a233a75da4f249d3b3356b64c8305a9fe5da830f10a5c',
                         'e1be22b3fc9625fb06d28acc0e720f16f56707a670b1d970346aa05a47c00992')


def cache_roots(p):
    return list(dict.fromkeys(
        x for x in (p.get('previous_v6_cache'), p.get('previous_v7_cache'), p.get('previous_v8_cache')) if
        x is not None))


def historical_cache(p, row, runtime=None, stepwise=False):
    for root in cache_roots(p):
        q = {**p, 'output': root}
        if stepwise: q = stepwise_cache_paths(q)
        folder = cache_dir(q, row)
        if not (folder / 'complete.json').is_file(): continue
        try:
            got = checked_cache(folder, row, VERIFIED_V6_V8_SHA256, runtime)
            if got is not None: return got
        except (RuntimeError, KeyError, ValueError, OSError) as exc:
            print(f'[HISTORICAL CACHE NOT REUSED] {folder}: {exc}', flush=True)
    return None


def full_cache(p, row, runtime=None):
    got = checked_cache(cache_dir(p, row), row, sha256(Path(__file__)), runtime)
    if got is not None: return got
    got = historical_cache(p, row, runtime)
    if got is not None: return got
    if len(row['targets']) == 1 and row['source_session'] == SESSIONS[-2]:
        got = checked_cache(cache_dir(stepwise_cache_paths(p), row), row, sha256(Path(__file__)), runtime)
        if got is not None: return got
        return historical_cache(p, row, runtime, stepwise=True)
    return None


def collect_cache(p, plan):
    import pandas as pd
    ids = [];
    ims = [];
    aud = [];
    runtime = None;
    origins = []
    for row in plan:
        got = full_cache(p, row, runtime)
        need(got is not None,
             f'Missing compatible complete inference cache: {row["key"]}. Run --mode all --collect-archive-drift.')
        folder, marker = got;
        current = marker['runtime']
        if runtime is None: runtime = current
        need(cache_runtime_signature(current) == cache_runtime_signature(runtime),
             'Mixed evaluation runtimes; use one consistent completed run')
        ids.append(pd.read_csv(folder / 'identity_margins.csv',
                               dtype={'identity': str, 'predicted_identity': str, 'nearest_impostor_identity': str,
                                      'centroid_predicted_identity': str, 'centroid_nearest_impostor_identity': str}))
        ims.append(pd.read_csv(folder / 'image_margins_and_matches.csv',
                               dtype={'identity': str, 'top1_identity': str, 'best_impostor_identity': str}))
        aud.append(pd.read_csv(folder / 'metric_reproduction.csv'))
        origins.append(dict(key=row['key'], path=str(folder), script_sha256=current['script_sha256'],
                            marker_sha256=sha256(folder / 'complete.json')))
    write_json(p['output'] / 'matched_cache_provenance.json', origins)
    return pd.concat(ids, ignore_index=True), pd.concat(ims, ignore_index=True), pd.concat(aud, ignore_index=True)


def validate_matched(ids, ims, aud):
    import numpy as np
    import pandas as pd
    keys = ['seed', 'fold', 'source_session', 'query_session', 'identity']
    need(len(ids) == 2 * 3 * 6 * 311 and len(ims) == 2 * 3 * 6 * 311 * 5 and len(aud) == 180,
         'Incomplete six-pair, three-seed results')
    need(not ids.duplicated(['method'] + keys).any() and not ims.duplicated(['method'] + keys + ['query_path']).any(),
         'Duplicate evaluation keys')
    for (method, seed, fold, s, t), group in ids.groupby(['method', 'seed', 'fold', 'source_session', 'query_session']):
        need(set(group.identity) == set(REFERENCE['roles'][str(fold)]['test']), 'Unexpected held-out identities')
        need(group.n_query_frames.eq(5).all() and group.n_gallery_identities.eq(311).all(),
             'Invalid gallery/query size')

    def join(frame, k):
        a = frame[frame.method == 'PST'];
        b = frame[frame.method == 'CST']
        m = a.merge(b, on=k, how='outer', suffixes=('_PST', '_CST'), validate='one_to_one', indicator=True)
        need(m['_merge'].eq('both').all(), 'Unmatched PST/CST observations')
        for field in ('gallery_path_hash', 'query_path_hash'):
            need(m[field + '_PST'].eq(m[field + '_CST']).all(), 'Different PST/CST ' + field)
        return m.drop(columns='_merge')

    mi = join(ids, keys);
    mq = join(ims, keys + ['query_path'])
    need(np.isfinite(mi[['identity_margin_PST', 'identity_margin_CST', 'centroid_margin_PST', 'centroid_margin_CST',
                         'query_centroid_norm_PST', 'query_centroid_norm_CST']].to_numpy()).all(),
         'Nonfinite identity margin')
    for method in METHODS:
        need(mi['query_centroid_norm_' + method].gt(MARGIN_EPS).all() and mi['query_centroid_norm_' + method].le(
            1.000002).all(), 'Invalid cached centroid norm')
        need(((mi['centroid_margin_' + method] * mi['query_centroid_norm_' + method] - mi[
            'identity_margin_' + method]).abs() <= 2e-6).all(), 'Cached dual-margin relation failed')
    return mi, mq


def summarize(mi, mq, out, centroid=False):
    import numpy as np
    import pandas as pd
    # Each fish is one held-out test identity in exactly one fold. Seed-average
    # SCALAR margins; never average embeddings or pool repeated seeds as fish.
    keys = ['source_session', 'query_session', 'fold', 'identity']
    field = 'centroid_margin' if centroid else 'identity_margin'
    measure = 'normalized_centroid_cosine_margin' if centroid else 'native_score_fused_margin'
    fish = mi.groupby(keys, as_index=False).agg(PST=(field + '_PST', 'mean'), CST=(field + '_CST', 'mean'),
                                                n_seeds=('seed', 'nunique'))
    need(fish.n_seeds.eq(3).all() and len(fish) == 6 * 311, 'Incomplete three-seed fish means')
    fish['delta'] = fish.CST - fish.PST
    fish['gap_days'] = [DAYS[t] - DAYS[s] for s, t in zip(fish.source_session, fish.query_session)]
    fish['margin_definition'] = measure
    write_csv(out / ('centroid_margins_seed_averaged.csv' if centroid else 'identity_margins_seed_averaged.csv'), fish)
    summaries = [];
    folds = []
    for s, t in PAIRS:
        f = fish[(fish.source_session == s) & (fish.query_session == t)]
        need(len(f) == 311, 'Expected 311 plotted identities')
        seedrows = mi[(mi.source_session == s) & (mi.query_session == t)]
        fold = f.groupby('fold')[['PST', 'CST', 'delta']].mean()
        need(len(fold) == 5, 'Expected five matched folds')
        d = fold.delta.to_numpy();
        mean = float(d.mean());
        sd = float(d.std(ddof=1));
        half = 2.776445105 * sd / math.sqrt(5)
        row = dict(source_session=s, query_session=t, gap_days=DAYS[t] - DAYS[s], n_fish=len(f), n_seeds=3, n_folds=5,
                   PST_mean=float(fold.PST.mean()), PST_sd=float(fold.PST.std(ddof=1)), CST_mean=float(fold.CST.mean()),
                   CST_sd=float(fold.CST.std(ddof=1)),
                   paired_delta=mean, paired_sd=sd, nominal_ci95_low=mean - half, nominal_ci95_high=mean + half,
                   positive_folds=int((d > 0).sum()),
                   PST_fish_median=float(f.PST.median()), CST_fish_median=float(f.CST.median()),
                   fish_positive_delta=int((f.delta > 0).sum()),
                   PST_negative_seed_margins=int((seedrows[field + '_PST'] < 0).sum()),
                   CST_negative_seed_margins=int((seedrows[field + '_CST'] < 0).sum()),
                   PST_rank1_error_seed_decisions=int(seedrows.rank1_correct_PST.eq(0).sum()),
                   CST_rank1_error_seed_decisions=int(seedrows.rank1_correct_CST.eq(0).sum()),
                   median_paired_fish_delta=float(f.delta.median()), margin_definition=measure,
                   n_seed_decisions=len(seedrows))
        summaries.append(row)
        folds.extend(
            dict(source_session=s, query_session=t, gap_days=row['gap_days'], fold=int(k), **r.to_dict()) for k, r in
            fold.iterrows())
    summary = pd.DataFrame(summaries);
    stem = 'matched_centroid_margin' if centroid else 'matched_identity_margin'
    write_csv(out / (stem + '_summary.csv'), summary);
    write_csv(out / (stem + '_by_fold.csv'), pd.DataFrame(folds))
    # Image-level comparisons are deliberately a SEPARATE table, not the boxplots.
    image_summary = []
    for s, t in PAIRS:
        g = mq[(mq.source_session == s) & (mq.query_session == t)]
        f = g.groupby('fold')[['image_margin_PST', 'image_margin_CST']].mean();
        d = f.image_margin_CST - f.image_margin_PST
        sd = float(d.std(ddof=1));
        half = 2.776445105 * sd / math.sqrt(5);
        mu = float(d.mean())
        image_summary.append(dict(source_session=s, query_session=t, gap_days=DAYS[t] - DAYS[s],
                                  PST_mean=float(f.image_margin_PST.mean()),
                                  CST_mean=float(f.image_margin_CST.mean()), paired_delta=mu, paired_sd=sd,
                                  nominal_ci95_low=mu - half, nominal_ci95_high=mu + half,
                                  positive_folds=int((d > 0).sum()),
                                  n_query_decisions=len(g)))
    write_csv(out / 'matched_image_margin_summary.csv', pd.DataFrame(image_summary))
    # LaTeX table uses equal-weight fold-level results, not pooled fish means.
    tex = [r'\begin{tabular}{lrrrr}', r'\toprule',
           r'Pair (days) & PST (mean $\pm$ SD) & CST (mean $\pm$ SD) & Paired $\Delta$ & Nominal 95\% CI \\',
           r'\midrule']
    for r in summaries:
        tex.append(f'{DISPLAY[r["source_session"]]}--{DISPLAY[r["query_session"]]} ({r["gap_days"]}) & '
                   f'${r["PST_mean"]:.4f} \\pm {r["PST_sd"]:.4f}$ & ${r["CST_mean"]:.4f} \\pm {r["CST_sd"]:.4f}$ & '
                   f'${r["paired_delta"]:+.4f}$ & [{r["nominal_ci95_low"]:.4f}, {r["nominal_ci95_high"]:.4f}] ' + r'\\')
    (out / (stem + '_table.tex')).write_text('\n'.join(tex + [r'\bottomrule', r'\end{tabular}']) + '\n',
                                             encoding='utf-8')
    return fish, summary


def save_figure(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    if 'PROVISIONAL_REVIEW_REQUIRED' in out.parts:
        fig.suptitle('PROVISIONAL - archived metric reproduction requires review', color='#8A3030', fontsize=10)
    fig.savefig(out / (name + '.png'), dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(out / (name + '.pdf'), bbox_inches='tight', facecolor='white')


def plot_margins(fish, summary, out):
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    colors = {'PST': '#3978A9', 'CST': '#D8783C'}
    lo = min(0., float(fish[['PST', 'CST']].min().min()));
    hi = max(0., float(fish[['PST', 'CST']].max().max()));
    pad = max(.02, .06 * (hi - lo))
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.1), sharey=True, layout='constrained')
    for k, ((s, t), ax) in enumerate(zip(PAIRS, axes.flat)):
        g = fish[(fish.source_session == s) & (fish.query_session == t)].sort_values('identity')
        # Same deterministic jitter per fish for both boxes. All outliers remain visible.
        jitter = np.random.default_rng(600 + k).uniform(-.105, .105, len(g))
        for i, method in enumerate(METHODS, 1):
            vals = g[method].to_numpy();
            col = colors[method]
            ax.scatter(i + jitter, vals, s=9, c=col, alpha=.29, linewidths=0, rasterized=True, zorder=2)
            ax.boxplot(vals, positions=[i], widths=.46, showfliers=False, patch_artist=True,
                       boxprops={'facecolor': (1, 1, 1, .28), 'edgecolor': col, 'linewidth': 1.2},
                       medianprops={'color': col, 'linewidth': 1.6}, whiskerprops={'color': col},
                       capprops={'color': col}, zorder=3)
        ax.axhline(0, color='#666666', linestyle='--', linewidth=.9, zorder=1)
        ax.set_ylim(lo - pad, hi + pad);
        ax.set_xlim(.55, 2.45);
        ax.set_xticks([1, 2], ['PST', 'CST'])
        ax.set_title(f'({chr(97 + k)}) {DISPLAY[s]} \u2192 {DISPLAY[t]} ({DAYS[t] - DAYS[s]} d; n={len(g)})',
                     fontweight='medium')
        ax.grid(axis='y', color='#cccccc', alpha=.3, linewidth=.7);
        ax.set_axisbelow(True)
        if k % 3 == 0: ax.set_ylabel('Five-frame identity margin')
    save_figure(fig, out, 'Fig6_matched_PST_CST_identity_margins');
    plt.close(fig)
    # Supplementary paired differences per fish; distinct from aggregate CIs.
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.8), sharey=True, layout='constrained')
    bound = max(.03, float(fish.delta.abs().max()) * 1.08)
    for k, ((s, t), ax) in enumerate(zip(PAIRS, axes.flat)):
        g = fish[(fish.source_session == s) & (fish.query_session == t)];
        v = g.delta.to_numpy();
        j = np.random.default_rng(800 + k).uniform(-.11, .11, len(v))
        ax.scatter(1 + j, v, s=9, alpha=.28, color='#4A7D79', linewidths=0, rasterized=True)
        ax.boxplot(v, positions=[1], widths=.42, showfliers=False);
        ax.axhline(0, color='#666666', ls='--', lw=.9)
        ax.set_ylim(-bound, bound);
        ax.set_xticks([1], ['CST - PST']);
        ax.set_xlim(.55, 1.45)
        ax.set_title(f'({chr(97 + k)}) {DISPLAY[s]} \u2192 {DISPLAY[t]} ({DAYS[t] - DAYS[s]} d)')
        if k % 3 == 0: ax.set_ylabel('Paired identity-margin change')
    save_figure(fig, out, 'Supp_paired_identity_margin_changes');
    plt.close(fig)


# The failure-case selection is independent of the plotting routine.
FAILURE_CATEGORIES = ('PST error corrected by CST', 'Both methods incorrect', 'New CST error')


def select_nature_failure_cases(mi, mq, args):
    """Fixed 93-day pair, fixed seed, actual image-level decisions.

    M is the normalized five-query/normalized gallery-centroid margin used in
    Figure 6. m is the individual-image margin. Never infer frame correctness
    from M or from a seed-averaged margin. Among eligible frame errors use
    near-zero M of an erroneous method, then |M|, |m| and stable identifiers.
    Enforce unique fish across the selected contact sheets and primary figure.
    """
    import numpy as np
    import pandas as pd
    keys = ['source_session', 'query_session', 'seed', 'fold', 'identity']

    def fixed(df):
        return df.loc[(df.source_session == 'S04') & (df.query_session == 'S07') &
                      (df.seed == args.failure_seed)].copy()

    ids = fixed(mi)
    frames = fixed(mq)
    fields = ['rank1_correct', 'predicted_identity', 'centroid_margin', 'identity_margin']
    keep = keys + [f'{field}_{m}' for field in fields for m in METHODS]
    need(not ids.duplicated(keys).any(), 'Duplicate fish-level failure selection keys')
    need(not frames.duplicated(keys + ['query_path']).any(), 'Duplicate failure query paths')
    need(len(ids) > 0 and len(frames) == 5 * len(ids) and frames.groupby(keys).size().eq(5).all(),
         'Incomplete fixed seed/93-day failure population')
    # Compare repeated fish-level margins to the authoritative identity table.
    repeated = [f'{f}_{m}' for f in ('centroid_margin', 'identity_margin') for m in METHODS]
    z = frames.merge(ids[keep], on=keys, validate='many_to_one', suffixes=('_frame', ''))
    need(len(z) == len(frames), 'Unmatched fish-level records')
    for col in repeated:
        if col + '_frame' in z:
            need(np.allclose(z[col], z[col + '_frame'], rtol=0, atol=2e-8), 'Frame/identity margin mismatch: ' + col)
            z = z.drop(columns=col + '_frame')
    for m in METHODS:
        c = z[f'image_rank1_correct_{m}'];
        f = z[f'rank1_correct_{m}']
        need(c.isin([0, 1]).all() and f.isin([0, 1]).all(), 'Invalid retrieval decision')
        need((z[f'top1_identity_{m}'].astype(str).eq(z.identity.astype(str)) == c.eq(1)).all(),
             'Frame label/decision mismatch')
        need((z[f'predicted_identity_{m}'].astype(str).eq(z.identity.astype(str)) == f.eq(1)).all(),
             'Fused label/decision mismatch')
    need(np.isfinite(
        z[[f'{f}_{m}' for f in ('centroid_margin', 'identity_margin', 'image_margin') for m in METHODS]].to_numpy(
            dtype=float)).all(), 'Nonfinite failure-case margins')
    p_ok = z.image_rank1_correct_PST.eq(1);
    c_ok = z.image_rank1_correct_CST.eq(1)
    z['category'] = np.select([~p_ok & c_ok, ~p_ok & ~c_ok, p_ok & ~c_ok], FAILURE_CATEGORIES, default='Both correct')
    z = z[z.category != 'Both correct'].copy()
    if z.empty:
        return z, z.copy(), z.copy(), pd.DataFrame(
            [dict(category=c, available_fish=0, available_near_zero_fish=0, main_figure_fish=0, report_fish=0) for c in
             FAILURE_CATEGORIES])

    def priority(r):
        # For both-wrong examples take BOTH margins from the SAME wrong method.
        values = [(abs(float(r[f'centroid_margin_{m}'])), abs(float(r[f'image_margin_{m}'])),
                   int(r[f'rank1_correct_{m}']), j, m)
                  for j, m in enumerate(METHODS) if not bool(r[f'image_rank1_correct_{m}'])]
        return min(values)

    ranked = [priority(r) for _, r in z.iterrows()]
    z['wrong_centroid_margin_abs'] = [r[0] for r in ranked]
    z['wrong_image_margin_abs'] = [r[1] for r in ranked]
    z['selected_wrong_method'] = [r[4] for r in ranked]
    z['selected_wrong_method_fused_correct'] = [r[2] for r in ranked]
    z['near_zero'] = z.wrong_centroid_margin_abs.le(args.near_zero)
    z['category_order'] = z.category.map({c: i for i, c in enumerate(FAILURE_CATEGORIES)})
    z = z.sort_values(['category_order', 'wrong_centroid_margin_abs', 'wrong_image_margin_abs',
                       'selected_wrong_method_fused_correct', 'identity', 'query_path'], kind='stable').reset_index(
        drop=True)
    # Reserve one example per represented category (scarcer categories first)
    # before filling the extra recovery slot, then the larger selection report.
    used = set();
    primary = [];
    additional = []
    cat_order = sorted(FAILURE_CATEGORIES,
                       key=lambda c: (z.loc[z.category == c, 'identity'].nunique(), FAILURE_CATEGORIES.index(c)))

    def take(cat, dest):
        available = z[(z.category == cat) & ~z.identity.isin(used)]
        if available.empty: return False
        r = available.iloc[0].copy();
        used.add(r.identity);
        dest.append(r);
        return True

    for c in cat_order: take(c, primary)
    # Two recoveries, one persistent failure, one newly introduced error.
    if args.failure_cases_per_category >= 2: take(FAILURE_CATEGORIES[0], primary)
    for c in cat_order:
        count = sum(r.category == c for r in primary)
        for _ in range(max(0, args.failure_cases_per_category - count)):
            if not take(c, additional): break

    def as_sorted(records):
        if not records: return z.iloc[0:0].copy()
        return pd.DataFrame(records).sort_values(
            ['category_order', 'wrong_centroid_margin_abs', 'wrong_image_margin_abs', 'identity', 'query_path'],
            kind='stable').reset_index(drop=True)

    main = as_sorted(primary);
    extra = as_sorted(additional)
    report = pd.concat([main, extra], ignore_index=True)
    report['report_page'] = report.index // 4 + 1
    report['report_panel'] = [chr(97 + i % 4) for i in report.index]
    main['main_panel'] = [chr(97 + i) for i in range(len(main))]
    report['main_panel'] = report.identity.map(main.set_index('identity').main_panel)
    need(report.identity.is_unique and main.identity.is_unique and len(main) <= 4,
         'Failure cases must use distinct fish')
    counts = pd.DataFrame([dict(category=c, available_fish=z.loc[z.category == c, 'identity'].nunique(),
                                available_near_zero_fish=z.loc[(z.category == c) & z.near_zero, 'identity'].nunique(),
                                main_figure_fish=int(main.category.eq(c).sum()),
                                report_fish=int(report.category.eq(c).sum())) for c in FAILURE_CATEGORIES])
    return z, main, report, counts


def nature_failure_grid(cases, data, geometry, review=False, synthetic=False, page_label=None, slots=None):
    """Three fixed-width image columns; actual 183-mm print width, <=170-mm height.

    Labels remain editable PDF text; neutral padding preserves all ROI content.
    Correctness is communicated with BOTH black text and an accessible border.
    A gray/blue/orange scheme distinguishes methods; correctness borders instead
    use blue vs vermilion (and explicit words), not color alone.
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    n = len(cases);
    need(1 <= n <= 4, 'Nature-style case grid supports 1-4 rows')
    slots = n if slots is None else int(slots);
    need(n <= slots <= 4, 'Invalid fixed page grid')
    mm = 25.4
    width = 183.0;
    left = 4.0;
    gap = 3.0;
    col = (width - 2 * left - 2 * gap) / 3
    # Height chosen from the dataset aspect ratio and capped at print size.
    # If crops are unusually square, contain the canvas without any distortion.
    desired = col / float(geometry['canvas_aspect'])
    image_h = min(desired, (170.0 - 17.0) / slots - 11.0)
    image_h = max(5.0, image_h)
    row_h = image_h + 11.0
    height = 13.0 + slots * row_h + 4.0
    need(height <= 170.0001, 'Figure exceeds print height')
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'sans-serif',
                         'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': 7})
    fig = plt.figure(figsize=(width / mm, height / mm), facecolor='white')

    def txt(x, y, s, **kw):
        return fig.text(x / width, y / height, s, **kw)

    if review or synthetic:
        txt(width - left, height - 1.6,
            'SYNTHETIC LAYOUT TEST' if synthetic else 'PROVISIONAL - archive review required',
            ha='right', va='top', fontsize=5.8, color='#555555')
    if page_label:
        txt(left, height - 1.6, page_label, ha='left', va='top', fontsize=5.8)
    for j, title in enumerate(('Query frame (S5)', 'PST image Rank-1 (S2)', 'CST image Rank-1 (S2)')):
        txt(left + j * (col + gap) + col / 2, height - 7, title, ha='center', va='center', fontsize=7,
            fontweight='bold')
    border_good = '#0072B2';
    border_bad = '#D55E00';
    border_query = '#6C6C6C'
    for i, (_, r) in enumerate(cases.iterrows()):
        top = height - 12.0 - i * row_h
        txt(left, top, chr(97 + i), fontsize=8, fontweight='bold', va='top')
        note = '' if bool(r.near_zero) else '  (outside near-zero threshold)'
        txt(left + 4.1, top, r.category + note, fontsize=6.5, va='top')
        fused = ' / '.join('correct' if bool(r[f'rank1_correct_{m}']) else 'incorrect' for m in METHODS)
        txt(width - left, top, 'Five-frame PST/CST: ' + fused, ha='right', va='top', fontsize=6)
        panel_top = top - 4.0;
        bottom = panel_top - image_h
        for j, m in enumerate((None, 'PST', 'CST')):
            x = left + j * (col + gap)
            rel = r.query_path if m is None else r[f'top1_gallery_path_{m}']
            im = roi_canvas(actual_roi_path(data, rel), geometry)
            # Always contain the full standardized canvas in the physical panel.
            # Add white padding for very low W/H, so every panel remains identical.
            from PIL import Image
            pixel_w = 1200;
            pixel_h = max(1, round(pixel_w * image_h / col))
            scale = min(pixel_w / im.width, pixel_h / im.height)
            rw, rh = max(1, round(im.width * scale)), max(1, round(im.height * scale))
            canvas = Image.new('RGB', (pixel_w, pixel_h), (255, 255, 255))
            canvas.paste(im.resize((rw, rh), Image.Resampling.LANCZOS), ((pixel_w - rw) // 2, (pixel_h - rh) // 2))
            ax = fig.add_axes([x / width, bottom / height, col / width, image_h / height])
            ax.imshow(np.asarray(canvas), aspect='auto', interpolation='antialiased')
            ax.set_axis_off()
            ok = None if m is None else bool(r[f'image_rank1_correct_{m}'])
            color = border_query if ok is None else border_good if ok else border_bad
            rect = Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, edgecolor=color, linewidth=.7,
                             clip_on=False)
            ax.add_patch(rect)
            center = x + col / 2
            if m is None:
                txt(center, bottom - 1.25, f'ID {r.identity}', ha='center', va='top', fontsize=6.5)
                txt(center, bottom - 4.15, f'Fold {int(r.fold)}, seed {int(r.seed)}', ha='center', va='top', fontsize=6)
            else:
                txt(center, bottom - 1.25, f'ID {r[f"top1_identity_{m}"]} | ' + ('Correct' if ok else 'Incorrect'),
                    ha='center', va='top', fontsize=6.5)
                txt(center, bottom - 4.15,
                    f'm = {float(r[f"image_margin_{m}"]):+.4f}; M = {float(r[f"centroid_margin_{m}"]):+.4f}',
                    ha='center', va='top', fontsize=6)
    # Legend in the caption, not a decorative key within the image grid.
    return fig


def export_failures(mi, mq, p, args, review=False, synthetic=False):
    """Publication-ready Nature-style grid and a multi-page candidate report."""
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    out = p['output'] / 'failure_cases';
    out.mkdir(parents=True, exist_ok=True)
    candidates, main, report, counts = select_nature_failure_cases(mi, mq, args)
    write_csv(out / 'failure_case_candidates_93d.csv', candidates)
    write_csv(out / 'failure_category_counts.csv', counts)
    write_csv(out / 'selected_failure_cases_93d.csv', report)
    write_csv(out / 'FigS_failure_cases_index.csv', main)
    if main.empty:
        (out / 'failure_examples_status.txt').write_text(
            'No actual image-level failures at the fixed 93-day pair and seed. No figure generated.\n',
            encoding='utf-8')
        write_json(out / 'failure_case_manifest.json',
                   dict(status='NO_ELIGIBLE_CASES', review_required=review, synthetic=synthetic))
        # Remove stale figures from THIS version only if new data has no cases.
        for name in ('FigS_failure_cases_93d.pdf', 'FigS_failure_cases_93d.png', 'Reviewer_failure_cases_93d.pdf',
                     'failure_examples_caption.tex'):
            if (out / name).is_file(): (out / name).unlink()
        return None
    geo = atlas_geometry(p, report, synthetic=synthetic, override=getattr(args, 'atlas_aspect', None))
    write_json(out / 'failure_case_geometry.json', geo)
    fig = nature_failure_grid(main, p['data'], geo, review, synthetic)
    # Do NOT use bbox_inches='tight': preserve exact final print dimensions.
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'FigS_failure_cases_93d.{ext}', dpi=600, facecolor='white')
    plt.close(fig)
    pdf = out / 'Reviewer_failure_cases_93d.pdf';
    tmp = out / 'Reviewer_failure_cases_93d.tmp.pdf'
    with PdfPages(tmp) as book:
        for k in range(0, len(report), 4):
            f = nature_failure_grid(report.iloc[k:k + 4], p['data'], geo, review, synthetic,
                                    page_label=f'Page {k // 4 + 1}', slots=4)
            book.savefig(f, dpi=600, facecolor='white');
            plt.close(f)
    os.replace(tmp, pdf)
    if (out / 'failure_examples_status.txt').is_file(): (out / 'failure_examples_status.txt').unlink()
    caption = (r'\caption{Representative image-level retrieval errors after 93 days ($S_2\rightarrow S_5$). '
               r'Each row shows the same held-out query ROI and the actual top-ranked gallery ROI under PST and replay-restricted CST. '
               r'Blue and vermilion outlines indicate correct and incorrect image-level matches, respectively. '
               r'$m$ is the difference between the highest correct and incorrect individual-image cosine similarities for the displayed frame; '
               r'$M$ is the normalized-centroid identity separation margin across five query frames, as defined for Fig.~6. '
               r'Cases were selected from a fixed seed (42) by image-level error category and increasing $|M|$ under an erroneous method, followed by $|m|$ and stable identifiers, with distinct fish. '
               f'Near zero was defined as $|M|\\leq {args.near_zero:g}$; any closest-available examples outside this threshold are marked. '
               r'Image-level retrieval outcomes need not equal the five-frame score-fused decision, which is indicated separately for each row in PST/CST order. Examples are illustrative and do not estimate category prevalence.}' + '\n')
    (out / 'failure_examples_caption.tex').write_text(caption, encoding='utf-8')
    manifest = dict(status='REVIEW_REQUIRED' if review else 'EXPORTED', review_required=review, synthetic=synthetic,
                    display_seed=args.failure_seed, gap_days=93, source_session='S04', query_session='S07',
                    near_zero_threshold=args.near_zero, selection_margin=CENTROID_MARGIN_DESCRIPTION,
                    error_level='individual image Rank-1', distinct_fish=True, main_cases=len(main),
                    report_cases=len(report),
                    main_near_zero_cases=int(main.near_zero.sum()), report_pages=math.ceil(len(report) / 4),
                    frame_geometry=geo, figure_width_mm=183, figure_height_mm_max=170,
                    files={name: sha256(out / name) for name in
                           ('FigS_failure_cases_93d.pdf', 'FigS_failure_cases_93d.png',
                            'Reviewer_failure_cases_93d.pdf', 'selected_failure_cases_93d.csv',
                            'FigS_failure_cases_index.csv', 'failure_category_counts.csv',
                            'failure_examples_caption.tex')})
    write_json(out / 'failure_case_manifest.json', manifest)
    print(
        f'[NATURE FAILURE FIGURE] {len(main)} distinct fish; {int(main.near_zero.sum())} within near-zero threshold; {len(report)} report examples. {out}',
        flush=True)
    return manifest


def export_error_roles(ids, ims, out):
    import pandas as pd
    rows = []
    for level, frame, correct, role in [('image', ims, 'image_rank1_correct', 'top1_gallery_role'),
                                        ('score_fused', ids, 'rank1_correct', 'predicted_gallery_role')]:
        for (m, seed, fold, s, t), g in frame.groupby(['method', 'seed', 'fold', 'source_session', 'query_session']):
            wrong = g[g[correct].eq(0)];
            counts = wrong[role].value_counts()
            n = len(wrong);
            a = int(counts.get('train', 0));
            b = int(counts.get('validation', 0));
            c = int(counts.get('test', 0))
            need(a + b + c == n, 'Incomplete error identity roles')
            rows.append(dict(level=level, method=m, seed=seed, fold=fold, source_session=s, query_session=t,
                             gap_days=DAYS[t] - DAYS[s], n_decisions=len(g), n_errors=n, wrong_to_train=a,
                             wrong_to_validation=b, wrong_to_test=c, wrong_to_train_validation=a + b,
                             share_wrong_to_train_validation_percent=100 * (a + b) / n if n else None))
    table = pd.DataFrame(rows);
    write_csv(out / 'error_gallery_roles_by_seed_fold_pair.csv', table)
    counts = ['n_decisions', 'n_errors', 'wrong_to_train', 'wrong_to_validation', 'wrong_to_test',
              'wrong_to_train_validation']
    for label, group in [('by_pair', ['level', 'method', 'source_session', 'query_session', 'gap_days']),
                         ('all_six_pairs', ['level', 'method'])]:
        a = table.groupby(group, as_index=False)[counts].sum();
        a['share_wrong_to_train_validation_percent'] = 100 * a.wrong_to_train_validation / a.n_errors.replace(0, float(
            'nan'))
        a['share_wrong_to_train_percent'] = 100 * a.wrong_to_train / a.n_errors.replace(0, float('nan'));
        a['share_wrong_to_validation_percent'] = 100 * a.wrong_to_validation / a.n_errors.replace(0, float('nan'));
        a['share_wrong_to_test_percent'] = 100 * a.wrong_to_test / a.n_errors.replace(0, float('nan'))
        write_csv(out / f'error_gallery_roles_{label}.csv', a)
    # Per-fold n and gallery role sizes; full gallery difficulty is unchanged.
    fold_counts = [dict(fold=f, train_identities=len(REFERENCE['roles'][str(f)]['train']),
                        validation_identities=len(REFERENCE['roles'][str(f)]['validation']),
                        test_identities=len(REFERENCE['roles'][str(f)]['test']),
                        test_query_images=5 * len(REFERENCE['roles'][str(f)]['test']), gallery_identities=311,
                        gallery_images=1555) for f in FOLDS]
    write_csv(out / 'fold_gallery_query_counts.csv', pd.DataFrame(fold_counts))


def finalize(p, args, plan):
    ids, ims, aud = collect_cache(p, plan)
    mi, mq = validate_matched(ids, ims, aud)
    root = p['output'];
    write_csv(root / 'all_identity_margins.csv', ids);
    write_csv(root / 'all_image_margins_and_matches.csv', ims)
    write_csv(root / 'metric_reproduction_audit.csv', aud)
    need('archive_review_required' in aud, 'V2 reproduction review status missing')
    flagged = aud[aud.archive_review_required.astype(str).str.lower().eq('true')]
    review = not flagged.empty
    # Report actual archive drift across every pair; avoid cancellation hiding large differences.
    report = []
    for (method, source, target), grp in aud.groupby(['method', 'source_session', 'query_session']):
        item = dict(method=method, source_session=source, query_session=target, gap_days=DAYS[target] - DAYS[source],
                    n_evaluations=len(grp),
                    outside_bound=int(grp.reproduction_status.eq('OUTSIDE_BOUND').sum()),
                    review_required=int(grp.archive_review_required.astype(str).str.lower().eq('true').sum()))
        for col in [x for x in grp.columns if x.startswith('delta_')]:
            scale = 1 if col == 'delta_mean_true_vs_impostor_margin' else 100
            unit = '_score' if scale == 1 else '_pp'
            item[col + '_mean' + unit] = float(grp[col].mean() * scale)
            item[col + '_max_abs' + unit] = float(grp[col].abs().max() * scale)
        report.append(item)
    import pandas as pd
    write_csv(root / 'archive_drift_by_pair.csv', pd.DataFrame(report))
    write_csv(root / 'archive_review_required.csv', flagged)
    if review:
        out = root / 'PROVISIONAL_REVIEW_REQUIRED';
        out.mkdir(exist_ok=True)
        (out / 'DO_NOT_USE_IN_MANUSCRIPT_YET.txt').write_text(
            'At least one archived metric or CST detail requires review. Figures and tables are diagnostic previews only. No archived result was modified. Do not replace manuscript results before reviewing the complete audit.\n',
            encoding='utf-8')
        print(f'[REVIEW REQUIRED] {len(flagged)}/180 evaluations. Figures are PROVISIONAL.', flush=True)
    else:
        out = root
    export_error_roles(ids, ims, out)
    fish, summary = summarize(mi, mq, out)
    centroid_fish, centroid_summary = summarize(mi, mq, out, centroid=True)
    if args.legacy_figures:
        plot_margins(fish, summary, out / 'figures')
    caption = (
        r'Matched PST and replay-restricted CST five-frame identity-separation margins for the six forward reference--query session pairs. '
        r'The margin is the mean query-to-correct-centroid cosine score minus the largest mean query-to-impostor-centroid score. '
        r'Each point represents one held-out fish, with its scalar margin averaged across three training seeds. '
        r'Each box contains $n=311$ distinct test identities across the five folds (933 fish--seed evaluations before averaging); '
        r'boxes show the median and interquartile range and whiskers extend to 1.5 times the interquartile range. '
        r'The dashed line indicates a zero margin. PST and CST use identical gallery and query images within each pair. The comparison is a retrospective diagnostic of the adopted checkpoints.')
    (out / 'six_pair_diagnostic_caption.tex').write_text(caption + '\n', encoding='utf-8')
    write_json(root / ('DIAGNOSTIC_COMPLETE_REVIEW_REQUIRED.json' if review else 'ANALYSIS_COMPLETE.json'),
               dict(status='REVIEW_REQUIRED' if review else 'WITHIN_ORIGINAL_ARCHIVE_BOUNDS',
                    review_required_evaluations=len(flagged), reference_id=REFERENCE_ID, checkpoints=90,
                    evaluations=180,
                    identity_rows=len(ids), image_rows=len(ims), figure_points_per_box=311,
                    figure_margin=CENTROID_MARGIN_DESCRIPTION, native_retrieval_margin=FUSED_MARGIN_DESCRIPTION,
                    paired_ci='nominal t CI across 5 paired fold means; dependent folds/pairs',
                    failure_seed=args.failure_seed, near_zero_threshold=args.near_zero, adopted_cst=ADOPTED_CST,
                    protocol=PROTOCOL,
                    retrospective_caution=CAUTION, reproduction_status_counts={str(k): int(v) for k, v in
                                                                               aud.reproduction_status.value_counts().items()},
                    archived_detail_status_counts={str(k): int(v) for k, v in
                                                   aud.archived_detail_status.value_counts().items()}))
    print('\n[FINAL SUMMARY]\n' + summary.to_string(index=False), flush=True)
    print('[REPRODUCTION AUDIT]', aud.reproduction_status.value_counts().to_dict(), flush=True)
    print('[ARCHIVED DETAIL AUDIT]', aud.archived_detail_status.value_counts().to_dict(), flush=True)
    print('[DONE]', out, flush=True)


def self_test():
    import torch
    import torch.nn.functional as F
    from types import SimpleNamespace
    # Orthogonal gallery centers; one fish has variable query directions.
    # The unnormalized query-mean score margin is intentionally not equal to
    # the normalized-query-centroid margin used by the old stepwise script.
    g = SimpleNamespace(embeddings=torch.tensor([[1., 0.]] * 5 + [[0., 1.]] * 5), identities=['A'] * 5 + ['B'] * 5)
    q = SimpleNamespace(embeddings=torch.tensor([[1., 0.]] * 3 + [[0., 1.]] * 2), identities=['A'] * 5)
    api = SimpleNamespace(build_prototypes=lambda _: (torch.eye(2), ['A', 'B']))
    ids, ims = score_rows(api, g, q, {}, [f'g{i}' for i in range(10)], [f'q{i}' for i in range(5)])
    need(len(ids) == 1 and len(ims) == 5 and abs(ids[0]['identity_margin'] - .2) < 1e-6,
         'Five-frame score-fusion formula test failed')
    expected_aug = float((F.normalize(q.embeddings.mean(0), dim=0) @ torch.eye(2))[0] -
                         (F.normalize(q.embeddings.mean(0), dim=0) @ torch.eye(2))[1])
    need(abs(ids[0]['centroid_margin'] - expected_aug) < 1e-6, 'August normalized centroid formula test failed')
    need(abs(ids[0]['identity_margin'] - expected_aug) > .01 and abs(
        ids[0]['centroid_margin'] * ids[0]['query_centroid_norm'] - ids[0]['identity_margin']) < 1e-6,
         'Dual-margin distinction failed')
    need(ids[0]['predicted_identity'] == ids[0]['centroid_predicted_identity'], 'Centroid rank equivalence failed')
    need(ims[0]['top1_gallery_path'].startswith('g') and ims[-1]['top1_identity'] == 'B',
         'Top-ranked reference export failed')
    need(abs(ap5_from_ranked_ids(['A', 'B', 'A', 'A', 'B'], 'A') - (1 + 2 / 3 + 3 / 4) / 5) < 1e-12,
         'AP@5 formula test failed')
    need(archive_status({'image_mapr': -.0021798940688845247}, 315, 63) == 'OUTSIDE_BOUND',
         'Reported error must stay outside original bound')
    need(archive_status({'image_mapr': -.0019}, 315, 63) == 'BOUNDED_DIAGNOSTIC', 'Bounded test failed')
    need(archive_status({'image_mapr': 0.0}, 315, 63) == 'EXACT_AGGREGATES', 'Exact test failed')
    need(len(REFERENCE['checkpoints']) == 90 and len(REFERENCE['metrics']) == 180 and len(
        REFERENCE['study8_stages']) == 45, 'Reference count mismatch')
    need(all(r['variant'] == ADOPTED_CST for r in REFERENCE['study8_stages']), 'Wrong adopted CST stages')
    need(REFERENCE['historical_selection']['primary'] != ADOPTED_CST, 'Historical selection was rewritten')
    print('[SELF-TEST PASS] Score fusion, margin sign, actual gallery-index lookup, embedded reference coverage.')


R4_STAGES = [('PST', 'S03', 'S04'), ('CST', 'S04', 'S05'),
             ('CST', 'S05', 'S06'), ('CST', 'S06', 'S07')]
R4_LABELS = [r'$S_1\rightarrow S_2$', r'$S_1\rightarrow S_2\rightarrow S_3$',
             r'$S_1\rightarrow S_2\rightarrow S_3\rightarrow S_4$',
             r'$S_1\rightarrow S_2\rightarrow S_3\rightarrow S_4\rightarrow S_5$']
R4_BASENAME = 'full_cst_stepwise_identity_margin'


def r4_plan(p, matched):
    """Four chronological stages; initial PST teacher is frozen in Study 8 design."""
    design_path = p['cst'] / 'experiment_design.json'
    need(sha256(design_path) == REFERENCE['design_sha256'], 'Study 8 design changed')
    design = read_json(design_path);
    lock = read_json(p['pst'] / 'selection_lock.json')
    locked = lock['selected_artifact_hashes']
    cst = {(r['seed'], r['fold'], r['source_session']): r for r in matched if r['method'] == 'CST'}
    result = []
    for index, (method, source, target) in enumerate(R4_STAGES, 1):
        for seed in SEEDS:
            for fold in FOLDS:
                if method == 'CST':
                    row = dict(cst[seed, fold, source])
                else:
                    teacher = design['teachers'][f'{seed}/{fold}']
                    cp = p[
                             'pst'] / f'seed_{seed:04d}' / 'pst' / 'train_S03_val_S03' / ENCODER / f'fold_{fold:02d}' / 'best_checkpoint.pt'
                    need(locked.get(cp.relative_to(p['pst']).as_posix()) == teacher['sha256'],
                         'Initial teacher not in original PST selection lock')
                    row = dict(key=f'PST/{seed}/{fold}/S03', method=method, seed=seed, fold=fold, source_session=source,
                               checkpoint=cp, expected_sha256=teacher['sha256'], best_epoch=None, stage=None,
                               initial_teacher=True)
                row.update(stage_index=index, targets=[target]);
                result.append(row)
    need(len(result) == 60, 'Incomplete R4 stage plan')
    return result


def initial_archive(p, row, target):
    # No historical metric is invented if the exact initial PST raw row is absent.
    for tag in (ENCODER, 'selected_pst', 'matched_pst_encoder', 'pst_matched'):
        folder = p[
                     'pst'] / 'locked_test_details' / 'PST' / tag / f'seed_{row["seed"]:04d}' / f'fold_{row["fold"]:02d}' / \
                 row['source_session']
        marker = folder / 'complete.json'
        if not marker.is_file(): continue
        rec = read_json(marker);
        k = rec.get('key', {})
        if not (k.get('checkpoint_sha256') == row['expected_sha256'] and k.get('encoder') == ENCODER
                and k.get('variant') == tag and int(k.get('seed', -1)) == row['seed'] and int(k.get('fold', -1)) == row[
                    'fold']
                and k.get('source') == row['source_session'] and k.get('phase') == 'test' and k.get('scope') == [
                    'full_test']): continue
        need(sha256(folder / 'raw.csv') == rec['raw_sha256'], 'Initial PST archive raw hash mismatch')
        with (folder / 'raw.csv').open(newline='', encoding='utf-8-sig') as f:
            rows = [r for r in csv.DictReader(f) if r['query_session'] == target]
        if len(rows) == 1:
            r = rows[0]
            for key, expected in [('seed', row['seed']), ('fold', row['fold']), ('best_epoch', row['best_epoch'])]:
                if key in r: need(int(r[key]) == expected, 'Initial PST archive ' + key + ' mismatch')
            return r, str(folder / 'raw.csv'), rec['raw_sha256']
    return None, '', ''


def check_initial_reproduction(R, api, cfg, g, q, row, target, ids, ims, args, p):
    """Same within-inference checks as V2, but initial teacher was not in its six-pair archive."""
    metrics, qr, ir = R.metric(api, cfg, g, q, row['fold'], row['source_session'], target, 'test')
    m = {**metrics, **R.factorial(api, g, q, metrics, R.ROLES[str(row['fold'])])}
    ref_ids = {str(r['true_identity']): str(r['mean_score_prediction']) for r in ir}
    need(len(ref_ids) == len(ids) and ref_ids == {r['identity']: r['predicted_identity'] for r in ids},
         'Initial PST fused predictions disagree')
    ref = {relative_image(r['query_path'], Path(cfg.data_root)): r for r in qr}
    need(len(ref) == len(ims) and set(ref) == {r['query_path'] for r in ims}, 'Initial PST query paths disagree')
    need(all(str(ref[x['query_path']]['true_identity']) == x['identity'] and str(
        ref[x['query_path']]['image_top1_identity']) == x['top1_identity'] and abs(
        float(ref[x['query_path']]['image_ap5']) - x['image_ap5']) < 1e-6 for x in ims),
         'Initial PST image retrieval/AP disagrees')
    need(abs(sum(x['rank1_correct'] for x in ids) / len(ids) - m['mean_score_rank1']) < 1e-8,
         'Initial PST fused R1 disagrees')
    need(abs(sum(x['image_ap5'] for x in ims) / len(ims) - m['image_mapr']) < 1e-6, 'Initial PST mAP disagrees')
    need(abs(sum(x['image_margin'] for x in ims) / len(ims) - m['mean_true_vs_impostor_margin']) < 1e-6,
         'Initial PST mean image margin disagrees')
    fields = ('image_mapr', 'image_rank1', 'mean_score_rank1', 'mean_true_vs_impostor_margin',
              'rank1_single_query_individual_gallery', 'rank1_single_query_centroid_gallery',
              'rank1_five_query_individual_gallery', 'rank1_five_query_centroid_gallery')
    old, path, digest = initial_archive(p, row, target)
    expected = {k: float(old[k]) for k in fields if old is not None and k in old and old[k] != ''}
    need(all(math.isfinite(float(m[k])) for k in fields) and all(math.isfinite(v) for v in expected.values()),
         'Nonfinite initial teacher metrics')
    errors = {k: float(m[k]) - v for k, v in expected.items()}
    complete = set(fields) <= set(expected)
    status = archive_status(errors, len(ims), len(ids)) if complete else 'INITIAL_ARCHIVE_NOT_VERIFIED'
    review = not complete or status == 'OUTSIDE_BOUND'
    need(status == 'EXACT_AGGREGATES' or (
                status == 'BOUNDED_DIAGNOSTIC' and args.allow_bounded_reproduction) or args.collect_archive_drift,
         f'{status}: initial teacher archive requires review; use --collect-archive-drift to generate provisional output, not to approve it.')
    role_map = {i: r for r in ('train', 'validation', 'test') for i in R.ROLES[str(row['fold'])][r]}
    for r in ids: r['predicted_gallery_role'] = role_map[r['predicted_identity']]
    for r in ims: r['top1_gallery_role'] = role_map[r['top1_identity']]
    return dict(method=row['method'], seed=row['seed'], fold=row['fold'], source_session=row['source_session'],
                query_session=target,
                checkpoint_sha256=row['expected_sha256'], best_epoch=row['best_epoch'],
                eval_batch_size=int(cfg.batch_size), eval_amp=bool(cfg.amp),
                reproduction_status=status, archive_review_required=review,
                archived_detail_status='INITIAL_PST_RAW_HASH_VERIFIED' if complete else 'INITIAL_PST_RAW_UNAVAILABLE_OR_INCOMPLETE',
                initial_archive_path=path, initial_archive_sha256=digest,
                **{f'recomputed_{k}': float(m[k]) for k in fields}, **{f'archived_{k}': v for k, v in expected.items()},
                **{f'delta_{k}': v for k, v in errors.items()})


def stepwise_cache_paths(p):
    return {**p, 'output': p['output'] / 'stepwise_inference_cache'}


def r4_cache(p, row, runtime=None):
    # Prefer the same full-pair evaluation for CST if available.
    if not row.get('initial_teacher'):
        got = full_cache(p, row, runtime)
        if got is not None: return got
    got = checked_cache(cache_dir(stepwise_cache_paths(p), row), row, sha256(Path(__file__)), runtime)
    if got is not None: return got
    return historical_cache(p, row, runtime, stepwise=True)


def r4_aggregate(df):
    import numpy as np
    need(set(df.stage) == {1, 2, 3, 4} and set(df.seed) == set(SEEDS) and set(df.fold) == set(FOLDS),
         'Unexpected stage, seed or fold')
    need(len(df) == 4 * 3 * 311 and not df.duplicated(['stage', 'seed', 'fold', 'identity']).any(),
         'Incomplete or duplicate fish/seed records')
    need(np.isfinite(df[['identity_margin', 'centroid_margin']].to_numpy()).all(), 'Nonfinite margin')
    for i, (method, s, t) in enumerate(R4_STAGES, 1):
        x = df[df.stage == i]
        need(set(x.method) == {method} and set(x.source_session) == {s} and set(x.query_session) == {t},
             'Incorrect stage')
        need(len(x) == 3 * 311 and x.n_query_frames.eq(5).all() and x.n_gallery_identities.eq(311).all(),
             'Wrong stage population')
        for seed in SEEDS:
            for fold in FOLDS:
                group = x[(x.seed == seed) & (x.fold == fold)]
                need(set(group.identity) == set(REFERENCE['roles'][str(fold)]['test']), 'Incorrect test identities')
    fish = df.groupby(['stage', 'fold', 'identity'], as_index=False).agg(identity_margin=('identity_margin', 'mean'),
                                                                         centroid_margin=('centroid_margin', 'mean'),
                                                                         n_seeds=('seed', 'nunique'))
    need(fish.n_seeds.eq(3).all() and not fish.duplicated(['stage', 'identity']).any(), 'Incorrect seed averaging')
    return fish


def r4_plot(fish, out, review=False):
    """Original four-stage August style, descriptive only (not the matched figure)."""
    import matplotlib.pyplot as plt
    import numpy as np
    vals = [fish.loc[fish.stage == i].sort_values('identity').centroid_margin.to_numpy() for i in range(1, 5)]
    counts = [len(x) for x in vals];
    need(counts == [311] * 4, 'Incomplete plotted sample')
    out.mkdir(parents=True, exist_ok=True)
    labels = ['S1 (initialization) \u2192 S2'] + [' \u2192 '.join(DISPLAY[x] for x in SESSIONS[:i + 1]) for i in
                                                  range(2, 5)]
    with plt.rc_context(
            {'font.family': 'DejaVu Sans', 'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'sans-serif'],
             'axes.unicode_minus': False, 'font.size': 11, 'pdf.fonttype': 42, 'ps.fonttype': 42,
             'axes.spines.top': True, 'axes.spines.right': True}):
        fig, ax = plt.subplots(figsize=(13, 6.2))
        ax.boxplot(vals, positions=np.arange(1, 5), showfliers=False, widths=.48, whis=1.5)
        rng = np.random.default_rng(123)
        for i, v in enumerate(vals, 1): ax.scatter(rng.normal(i, .035, size=len(v)), v, s=10, alpha=.20, linewidths=0,
                                                   rasterized=True)
        ax.axhline(0, linestyle='--', linewidth=1.2, color='#1f77b4')
        ax.set_ylabel('Full-gallery identity separation margin');
        ax.set_xlabel('Model stage', labelpad=12)
        ax.set_title('Step-wise identity separation: replay-restricted CST')
        ax.set_xticks(np.arange(1, 5), labels, rotation=0, ha='center', fontsize=10)
        ax.grid(axis='y', linestyle='--', alpha=.3);
        ax.margins(x=.06);
        ax.set_axisbelow(True)
        fig.tight_layout(rect=(0, 0, 1, .95) if review else None)
        save_figure(fig, out, R4_BASENAME);
        plt.close(fig)
    cap = (r'Descriptive identity separation margins along the sequential adaptation path. '
           r'The first box represents the initial PST model; the following three represent replay-restricted CST. '
           f'Each box contains $n={counts[0]}$ distinct held-out fish across five identity-disjoint folds, '
           r'with one scalar margin per fish averaged over three training seeds. '
           r'The margin is the cosine similarity between the normalized five-frame query centroid and the correct normalized gallery centroid '
           r'minus the highest similarity to an incorrect normalized gallery centroid. '
           r'Positive values indicate separation in favor of the true identity; the dashed line marks zero. '
           r'Points show individual fish, boxes the median and interquartile range, and whiskers observations within 1.5 times the interquartile range. '
           r'Test sessions differ across stages, so the sequence is descriptive and cannot alone establish an adaptation effect.')
    (out / 'Fig6_caption.tex').write_text('\\caption{' + cap + '}\n', encoding='utf-8')
    if review: (out / 'REVIEW_REQUIRED.txt').write_text(
        'Provisional diagnostic: historical reproduction or initial archive evidence requires review.\n',
        encoding='utf-8')
    return counts


def r4_finalize(p, plan, runtime=None):
    import pandas as pd
    frames = [];
    audits = [];
    origins = []
    for row in plan:
        got = r4_cache(p, row, runtime)
        need(got is not None, f'Missing stepwise cache: {row["key"]}. Run --mode stepwise first.')
        folder, marker = got
        if runtime is None: runtime = marker['runtime']
        need(cache_runtime_signature(marker['runtime']) == cache_runtime_signature(runtime),
             'Mixed stepwise inference runtimes')
        t = row['targets'][0];
        i = row['stage_index']
        f = pd.read_csv(folder / 'identity_margins.csv',
                        dtype={'identity': str, 'predicted_identity': str, 'nearest_impostor_identity': str,
                               'centroid_predicted_identity': str, 'centroid_nearest_impostor_identity': str})
        a = pd.read_csv(folder / 'metric_reproduction.csv')
        f = f[f.query_session == t].copy();
        a = a[a.query_session == t].copy()
        need(len(a) == 1, 'Incomplete adjacent-stage reproduction record')
        ar = a.iloc[0]
        need(ar['method'] == row['method'] and int(ar['seed']) == row['seed'] and int(ar['fold']) == row['fold'] and ar[
            'source_session'] == row['source_session'] and ar['checkpoint_sha256'] == row['expected_sha256'],
             'Wrong adjacent-stage cache provenance')
        f['stage'] = i;
        a['stage'] = i
        frames.append(f);
        audits.append(a)
        origins.append(
            dict(key=row['key'], stage=i, target=t, path=str(folder), checkpoint_sha256=row['expected_sha256'],
                 script_sha256=marker['runtime']['script_sha256'], marker_sha256=sha256(folder / 'complete.json')))
    data = pd.concat(frames, ignore_index=True);
    a = pd.concat(audits, ignore_index=True);
    fish = r4_aggregate(data)
    review = bool(a.archive_review_required.astype(str).str.lower().eq('true').any())
    root = p['output'] / 'R4_Fig6_stepwise';
    root.mkdir(parents=True, exist_ok=True)
    out = root / ('PROVISIONAL_REVIEW_REQUIRED' if review else 'figures')
    write_csv(root / 'all_stepwise_identity_margins.csv', data);
    write_csv(root / 'stepwise_identity_margins_seed_averaged.csv', fish);
    write_csv(root / 'metric_reproduction_audit.csv', a)
    counts = r4_plot(fish, out, review)
    summary = fish.groupby('stage').centroid_margin.agg(n='size', median='median', minimum='min',
                                                        maximum='max').reset_index()
    summary['session_path'] = [' -> '.join(DISPLAY[x] for x in SESSIONS[:i + 1]) for i in range(1, 5)]
    write_csv(root / 'sample_size_per_stage.csv', summary)
    write_json(root / 'figure_manifest.json',
               dict(adopted_cst=ADOPTED_CST, counts=counts, review_required=review, reference_id=REFERENCE_ID,
                    runtime=runtime, caution=CAUTION, cache_provenance=origins,
                    figure=str(out / (R4_BASENAME + '.png')), script_sha256=sha256(Path(__file__))))
    print(summary.to_string(index=False), flush=True);
    print('[R4 PROVISIONAL]' if review else '[R4 DONE]', out, flush=True)


def run_stepwise(B, R, p, args, plan, runtime):
    for i, row in enumerate(plan, 1):
        got = r4_cache(p, row, runtime)
        if got is not None:
            print(f'[R4 {i}/60 REUSE] {row["key"]} -> {row["targets"][0]}', flush=True);
            continue
        print(f'[R4 {i}/60 INFER] {row["key"]} -> {row["targets"][0]}', flush=True)
        # Missing adjacent pairs have separate caches: never write a subset into a full-pair cache.
        evaluate_checkpoint(B, R, stepwise_cache_paths(p), args, row, runtime)
    r4_finalize(p, plan, runtime)


def r4_self_test():
    import pandas as pd
    import tempfile
    rows = []
    for i, (m, s, t) in enumerate(R4_STAGES, 1):
        for seed in SEEDS:
            for fold in FOLDS:
                for j, identity in enumerate(REFERENCE['roles'][str(fold)]['test']):
                    rows.append(dict(stage=i, method=m, source_session=s, query_session=t, seed=seed, fold=fold,
                                     identity=identity, n_query_frames=5, n_gallery_identities=311,
                                     identity_margin=.1 * i + .002 * j - .12,
                                     centroid_margin=(.1 * i + .002 * j - .12) / .8))
    with tempfile.TemporaryDirectory() as d:
        path = Path(d);
        fish = r4_aggregate(pd.DataFrame(rows));
        need(r4_plot(fish, path) == [311] * 4, 'Incorrect synthetic counts')
        need((path / (R4_BASENAME + '.png')).is_file() and (path / (R4_BASENAME + '.pdf')).is_file(), 'Plot missing')
        need('$n=311$' in (path / 'Fig6_caption.tex').read_text(), 'Sample size missing from caption')
        try:
            r4_aggregate(pd.DataFrame(rows[:-1]))
        except RuntimeError:
            pass
        else:
            raise RuntimeError('Missing fish/seed record was not rejected')
    need(cache_runtime_signature(
        dict(script_sha256='old', protocol=PROTOCOL, device='cuda:0')) == cache_runtime_signature(
        dict(script_sha256='new', protocol=PROTOCOL, device='cuda:0')), 'V2 runtime comparison failed')
    print(
        '[SELF-TEST PASS] R4 four stages, 311 unique fish per stage, three seeds, missing-data rejection, plot and caption.')


def cache_compatibility_self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = dict(root=Path(d), output=Path(d) / 'new');
        p['output'].mkdir()
        row = dict(key='CST/42/1/S04', method='CST', seed=42, fold=1, source_session='S04', targets=['S05'],
                   expected_sha256='a' * 64)
        folder = cache_dir(p, row);
        folder.mkdir(parents=True)
        for name in ('identity_margins.csv', 'image_margins_and_matches.csv'):
            (folder / name).write_text('identity_margin,centroid_margin,query_centroid_norm\n.1,.2,.5\n',
                                       encoding='utf-8')
        (folder / 'metric_reproduction.csv').write_text(
            'method,seed,fold,source_session,query_session,checkpoint_sha256,archive_review_required\nCST,42,1,S04,S05,' + 'a' * 64 + ',False\n',
            encoding='utf-8')
        runtime = dict(script_sha256=sha256(Path(__file__)), protocol=PROTOCOL, device='cuda:0',
                       collect_archive_drift=True)
        marker = dict(key=row['key'], reference_id=REFERENCE_ID, checkpoint_sha256=row['expected_sha256'],
                      runtime=runtime,
                      files={name: sha256(folder / name) for name in
                             ('identity_margins.csv', 'image_margins_and_matches.csv', 'metric_reproduction.csv')})
        write_json(folder / 'complete.json', marker)
        need(full_cache(p, row, runtime) is not None, 'V6 resume failed')
        old = dict(marker, runtime=dict(runtime,
                                        protocol='P08_v2_common_runtime_native_amp_benchmark_off_archive_drift_review'))
        write_json(folder / 'complete.json', old)
        try:
            full_cache(p, row)
        except RuntimeError:
            pass
        else:
            raise RuntimeError('Old protocol was accepted')
        write_json(folder / 'complete.json', marker)
        (folder / 'identity_margins.csv').write_text('identity_margin\n.1\n', encoding='utf-8')
        marker['files']['identity_margins.csv'] = sha256(folder / 'identity_margins.csv');
        write_json(folder / 'complete.json', marker)
        try:
            full_cache(p, row)
        except RuntimeError:
            pass
        else:
            raise RuntimeError('Missing centroid fields were accepted')
        (folder / 'identity_margins.csv').write_text('corrupted\n', encoding='utf-8')
        try:
            full_cache(p, row)
        except RuntimeError:
            pass
        else:
            raise RuntimeError('Corrupt cache was accepted')
    print('[SELF-TEST PASS] V6 resume; old protocol, missing centroid fields and corrupted cache rejected.')


# August-style plot palette: consistent method colors across matched groups.
PST_COLOR = '#1f77b4'
CST_COLOR = '#ff7f0e'
GOOD_COLOR = '#26734D'
BAD_COLOR = '#B74646'


def grouped_stepwise_plot(initial, fish, out, near_zero=.02):
    """August box-and-jitter aesthetic, now with same-session paired comparisons."""
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    out.mkdir(parents=True, exist_ok=True)
    x0 = initial[initial.stage == 1].sort_values('identity')
    need(len(x0) == 311 and x0.identity.nunique() == 311 and x0.n_seeds.eq(3).all(), 'Incomplete initial PST fish')
    baseline = x0.centroid_margin.to_numpy();
    need(np.isfinite(baseline).all(), 'Nonfinite baseline')
    # Wider separation for the paired boxes than in V5, keeping August's
    # 13 x 6.2 inch canvas, horizontal labels, jitter and dashed y grid.
    positions = [1., 2.65, 4.30, 5.95];
    offset = .29;
    groups = [];
    summary = []
    rng = np.random.default_rng(123)

    def add(stage, method, pos, arr, jitter, d=None):
        groups.append((stage, method, pos, arr, jitter))
        s, t = R4_STAGES[stage - 1][1:]
        row = dict(stage=stage, method=method, source_session=s, query_session=t, gap_days=DAYS[t] - DAYS[s],
                   n_fish=len(arr), n_seeds=3, n_folds=5, margin_definition='normalized_centroid_cosine_margin',
                   median=float(np.median(arr)), q1=float(np.quantile(arr, .25)), q3=float(np.quantile(arr, .75)),
                   n_negative_mean_margins=int((arr < 0).sum()),
                   n_near_zero_mean_margins=int((abs(arr) <= near_zero).sum()))
        if d is not None: row.update(median_paired_delta=float(np.median(d)), n_fish_improved=int((d > 0).sum()))
        summary.append(row)

    add(1, 'PST', positions[0], baseline, rng.normal(0, .035, len(baseline)))
    labels = ['S1 (initialization) \u2192 S2\n29 days\nCommon baseline']
    for i, (_, s, t) in enumerate(R4_STAGES[1:], 2):
        f = fish[(fish.source_session == s) & (fish.query_session == t)].sort_values('identity')
        need(len(f) == 311 and f.identity.nunique() == 311 and f.n_seeds.eq(3).all(), 'Incomplete matched stage')
        need(set(f.identity) == set(x0.identity), 'Matched stage identity population differs')
        a = f.PST.to_numpy();
        b = f.CST.to_numpy();
        d = b - a
        need(np.isfinite(np.r_[a, b]).all(), 'Nonfinite margin')
        j = rng.normal(0, .035, len(a))  # same fish, same horizontal displacement within each pair
        add(i, 'PST', positions[i - 1] - offset, a, j, d);
        add(i, 'CST', positions[i - 1] + offset, b, j, d)
        label = ' \u2192 '.join(DISPLAY[x] for x in SESSIONS[:i + 1])
        labels.append(label + f'\n{DAYS[t] - DAYS[s]} days\n' + r'$\widetilde{\Delta}$' + f' = {np.median(d):+.3f}')
    with plt.rc_context(
            {'font.family': 'DejaVu Sans', 'font.sans-serif': ['DejaVu Sans', 'Liberation Sans', 'sans-serif'],
             'axes.unicode_minus': False, 'font.size': 11, 'pdf.fonttype': 42, 'ps.fonttype': 42,
             'axes.spines.top': True, 'axes.spines.right': True, 'axes.labelsize': 12, 'xtick.labelsize': 10}):
        fig, ax = plt.subplots(figsize=(13, 6.2));
        fig.subplots_adjust(left=.085, right=.985, bottom=.22, top=.81)
        lo = min(0., min(float(x[3].min()) for x in groups));
        hi = max(0., max(float(x[3].max()) for x in groups));
        span = max(.10, hi - lo)
        for stage, method, pos, arr, jitter in groups:
            color = PST_COLOR if method == 'PST' else CST_COLOR
            median_color = PST_COLOR if method == 'PST' else CST_COLOR
            # The original August plot showed every fish, unfilled boxes,
            # width .48, jitter SD .035, point size 10, alpha .20.
            ax.scatter(pos + jitter, arr, s=10, alpha=.20, c=color, linewidths=0, rasterized=True, zorder=2)
            ax.boxplot([arr], positions=[pos], widths=.48, showfliers=False, whis=1.5,
                       boxprops=dict(color='#303030', linewidth=1.05),
                       medianprops=dict(color=median_color, linewidth=1.45),
                       whiskerprops=dict(color='#303030', linewidth=.9), capprops=dict(color='#303030', linewidth=.9),
                       zorder=3)
        for left, right in zip(positions[:-1], positions[1:]): ax.axvline((left + right) / 2, color='#d0d0d0',
                                                                          linewidth=.7, zorder=0)
        ax.axhline(0, color='#1f77b4', linewidth=1.2, linestyle='--', zorder=1)
        left_pad = (positions[1] - positions[0]) / 2;
        right_pad = (positions[-1] - positions[-2]) / 2
        ax.set_xticks(positions, labels, rotation=0, ha='center');
        ax.set_xlim(positions[0] - left_pad, positions[-1] + right_pad);
        ax.set_ylim(lo - .07 * span, hi + .08 * span)
        ax.set_ylabel('Full-gallery identity separation margin');
        ax.set_xlabel('Model stage', labelpad=10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7));
        ax.grid(axis='y', linestyle='--', alpha=.3);
        ax.set_axisbelow(True)
        fig.suptitle('Step-wise identity separation: PST and CST', fontsize=14, y=.965)
        ax.legend(handles=[
            Line2D([0], [0], marker='o', color='none', markerfacecolor=PST_COLOR, markeredgecolor=PST_COLOR,
                   markersize=7, label='PST'),
            Line2D([0], [0], marker='o', color='none', markerfacecolor=CST_COLOR, markeredgecolor=CST_COLOR,
                   markersize=7, label='CST')],
                  loc='lower center', bbox_to_anchor=(.5, 1.035), ncol=2, frameon=False, fontsize=11)
        # Avoid save_figure replacing the scientific title with a warning.
        if 'PROVISIONAL_REVIEW_REQUIRED' in out.parts:
            fig.text(.985, .985, 'PROVISIONAL - archive review required', ha='right', va='top', color=BAD_COLOR,
                     fontsize=8)
        fig.savefig(out / 'Fig6_matched_stepwise_identity_margins.png', dpi=600, bbox_inches='tight', facecolor='white')
        fig.savefig(out / 'Fig6_matched_stepwise_identity_margins.pdf', bbox_inches='tight', facecolor='white');
        plt.close(fig)
    table = pd.DataFrame(summary);
    write_csv(out / 'Fig6_stage_statistics.csv', table)
    cap = (r'Identity separation margins for PST and replay-restricted CST along the sequential adaptation path. '
           r'The first box shows the common initial PST model; subsequent PST--CST pairs use identical gallery and query images within each reference--test session pair. '
           r'Cumulative session labels indicate the CST history through the penultimate session, whereas PST is trained only on the latest reference session; the final session in each label is the test session. '
           r'Each box contains $n=311$ distinct held-out fish, with scalar margins averaged over three seeds across five identity-disjoint folds. '
           r'Following the original centroid analysis, $M_i=\hat{\mathbf q}_i^{\top}\mathbf c_i-\max_{j\ne i}\hat{\mathbf q}_i^{\top}\mathbf c_j$, '
           r'where $\hat{\mathbf q}_i$ and $\mathbf c_j$ are the L2-normalized means of the five query and five gallery embeddings, respectively. '
           r'This geometric diagnostic normalizes the query centroid; the manuscript\'s score-fused retrieval uses the mean of the five cosine scores without query-centroid renormalization. '
           r'$\widetilde{\Delta}$ denotes the median within-fish CST minus PST margin change. '
           r'Points show individual fish, boxes the median and interquartile range, and whiskers observations within 1.5 times the interquartile range. '
           r'The dashed line marks zero. Cross-stage differences remain descriptive because sessions and elapsed times differ.')
    # Avoid an escaped apostrophe in the generated LaTeX caption.
    cap = cap.replace("manuscript\\'s", "manuscript's")
    (out / 'Fig6_caption.tex').write_text('\\caption{' + cap + '}\n', encoding='utf-8')
    return table


def atlas_candidates(mi, mq, args):
    """All fish-pairs with any fused error; supplementary frame-only/challenging cases.
    Count actual paired decisions at a fixed seed, not sign of the seed-average.
    One case per fish and forward pair; the displayed seed is selected by an explicit rule.
    """
    import numpy as np
    import pandas as pd
    keys = ['source_session', 'query_session', 'fold', 'identity', 'seed']
    a = mq.copy()
    p = a.image_rank1_correct_PST.eq(1);
    c = a.image_rank1_correct_CST.eq(1)
    a['frame_recovered'] = (~p & c).astype(int);
    a['frame_persistent'] = (~p & ~c).astype(int);
    a['frame_new_error'] = (p & ~c).astype(int)
    a['frame_p_correct'] = p.astype(int);
    a['frame_c_correct'] = c.astype(int)
    im = a.groupby(keys, as_index=False).agg(n_frames=('query_path', 'size'),
                                             frame_recovered=('frame_recovered', 'sum'),
                                             frame_persistent=('frame_persistent', 'sum'),
                                             frame_new_error=('frame_new_error', 'sum'),
                                             frame_p_correct=('frame_p_correct', 'sum'),
                                             frame_c_correct=('frame_c_correct', 'sum'))
    z = mi.merge(im, on=keys, validate='one_to_one');
    need(len(z) == len(mi) and z.n_frames.eq(5).all(), 'Incomplete paired query frames')
    p = z.rank1_correct_PST.eq(1);
    c = z.rank1_correct_CST.eq(1)
    z['recovered'] = (~p & c).astype(int);
    z['persistent'] = (~p & ~c).astype(int);
    z['new_error'] = (p & ~c).astype(int);
    z['both_correct'] = (p & c).astype(int)
    z['absolute_margin'] = np.minimum(abs(z.centroid_margin_PST), abs(z.centroid_margin_CST))
    z['wrong_margin_abs'] = np.minimum(np.where(p, np.inf, abs(z.centroid_margin_PST)),
                                       np.where(c, np.inf, abs(z.centroid_margin_CST)))
    z['seed_order'] = z.seed.map(
        {s: i for i, s in enumerate((args.failure_seed,) + tuple(s for s in SEEDS if s != args.failure_seed))})
    rows = []
    for k, g in z.groupby(keys[:-1], sort=False):
        need(set(g.seed) == set(SEEDS) and len(g) == 3, 'Missing seed-level case decisions')
        counts = {c: int(g[c].sum()) for c in
                  ('recovered', 'persistent', 'new_error', 'both_correct', 'frame_recovered', 'frame_persistent',
                   'frame_new_error')}
        if counts['recovered'] == 3:
            cat = 'Consistent recovery';eligible = g[g.recovered.eq(1)]
        elif counts['recovered'] > 0:
            cat = 'Partial recovery';eligible = g[g.recovered.eq(1)]
        elif counts['persistent'] > 0:
            cat = 'Persistent failure';eligible = g[g.persistent.eq(1)]
        elif counts['new_error'] > 0:
            cat = 'New CST failure';eligible = g[g.new_error.eq(1)]
        elif counts['frame_recovered'] > 0:
            cat = 'Frame-only recovery';eligible = g[g.frame_recovered.gt(0)]
        elif counts['frame_persistent'] + counts['frame_new_error'] > 0:
            cat = 'Frame-only failure';eligible = g[(g.frame_persistent + g.frame_new_error).gt(0)]
        else:
            cat = 'Challenging correct';eligible = g
        # Prefer an eligible near-zero case (R5 Q4.5), then the fixed seed order.
        # If no eligible seed is near zero, retain the closest available margin.
        eligible = eligible.copy()
        eligible['challenge'] = np.where(np.isfinite(eligible.wrong_margin_abs), eligible.wrong_margin_abs,
                                         eligible.absolute_margin)
        near = eligible[eligible.challenge.le(args.near_zero)]
        r = (near.sort_values(['seed_order', 'challenge']) if not near.empty else eligible.sort_values(
            ['challenge', 'seed_order'])).iloc[0]
        challenge = float(r.challenge)
        rows.append(dict(zip(keys[:-1], k), category=cat, display_seed=int(r.seed), challenge=challenge,
                         near_zero=challenge <= args.near_zero,
                         pst_correct_seeds=int(g.rank1_correct_PST.sum()),
                         cst_correct_seeds=int(g.rank1_correct_CST.sum()),
                         pst_mean_margin=float(g.centroid_margin_PST.mean()),
                         cst_mean_margin=float(g.centroid_margin_CST.mean()),
                         paired_mean_margin_delta=float((g.centroid_margin_CST - g.centroid_margin_PST).mean()),
                         pst_mean_fused_margin=float(g.identity_margin_PST.mean()),
                         cst_mean_fused_margin=float(g.identity_margin_CST.mean()),
                         paired_mean_fused_margin_delta=float((g.identity_margin_CST - g.identity_margin_PST).mean()),
                         margin_definition='normalized_centroid_cosine_margin', **counts))
    candidates = pd.DataFrame(rows)
    cats = ['Consistent recovery', 'Partial recovery', 'Persistent failure', 'New CST failure', 'Frame-only recovery',
            'Frame-only failure', 'Challenging correct']
    candidates['category_order'] = candidates.category.map({k: i for i, k in enumerate(cats)})
    candidates['gap_days'] = [DAYS[t] - DAYS[s] for s, t in zip(candidates.source_session, candidates.query_session)]
    candidates = candidates.sort_values(
        ['category_order', 'gap_days', 'challenge', 'source_session', 'query_session', 'identity'],
        ascending=[True, False, True, True, True, True]).reset_index(drop=True)
    candidates['selected'] = False
    for (_, _, cat), g in candidates.groupby(['source_session', 'query_session', 'category'], sort=False):
        if cat in cats[:4]:
            limit = len(g) if args.atlas_max_errors == 0 else args.atlas_max_errors
        elif cat == 'Challenging correct':
            limit = args.atlas_challenging
        else:
            limit = args.atlas_frame_cases
        candidates.loc[g.head(limit).index, 'selected'] = True
    chosen = candidates[candidates.selected].copy().reset_index(drop=True);
    chosen['pdf_page'] = chosen.index + 2
    return candidates, chosen, z


def actual_roi_path(data, rel):
    root = Path(data).resolve();
    path = (root / str(rel)).resolve()
    need(root in path.parents and path.is_file(), f'Missing actual image: {path}')
    return path


def roi_dimensions(path):
    """Metadata-only width/height after EXIF orientation, no image rewriting."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        if im.getexif().get(274, 1) in (5, 6, 7, 8): w, h = h, w
    need(w > 0 and h > 0, f'Invalid image dimensions: {path}')
    return int(w), int(h)


def atlas_geometry(p, selected_frames, synthetic=False, override=None):
    """Use one W/H ratio for ALL pages, independent of case selection.

    Default = arithmetic mean of the original W/H ratios over the verified
    archived ROI path entries (not the subset of difficult cases). Synthetic
    tests have no dataset manifest and use their explicitly synthetic paths.
    """
    import numpy as np
    if synthetic:
        paths = sorted(set(str(x) for field in ('query_path', 'top1_gallery_path_PST', 'top1_gallery_path_CST') for x in
                           selected_frames[field]))
        population = 'synthetic selected unique ROI paths (layout test only)'
    else:
        manifest = p['cst'] / 'dataset_manifest.csv'
        need(sha256(manifest) == REFERENCE['dataset_manifest_sha256'], 'ROI dimension population manifest changed')
        with manifest.open(newline='', encoding='utf-8-sig') as f:
            paths = [r['path'] for r in csv.DictReader(f)]
        need(len(paths) == len(set(paths)) == REFERENCE['dataset_images'], 'Unexpected archived ROI path population')
        population = 'all archived pool/support ROI path entries; each path counted once'
    need(bool(paths), 'Cannot estimate atlas aspect ratio from empty ROI population')
    ratios = []
    for rel in paths:
        w, h = roi_dimensions(actual_roi_path(p['data'], rel));
        ratios.append(w / h)
    mean = float(np.mean(ratios));
    ratio = mean if override is None else float(override)
    need(math.isfinite(ratio) and .25 <= ratio <= 12,
         'Unexpected atlas aspect ratio; use explicit --atlas-aspect if needed')
    # Bound both pixel dimensions, while preserving the requested average ratio.
    long_side = 900
    if ratio >= 1:
        W, H = long_side, max(1, round(long_side / ratio))
    else:
        W, H = max(1, round(long_side * ratio)), long_side
    geometry = dict(population=population, n_roi_paths=len(paths), mean_original_aspect=mean,
                    median_original_aspect=float(np.median(ratios)), minimum_original_aspect=float(min(ratios)),
                    maximum_original_aspect=float(max(ratios)), requested_aspect=ratio, aspect_override=override,
                    canvas_width_px=int(W), canvas_height_px=int(H), canvas_aspect=W / H,
                    fit='proportional contain with centered neutral padding; no crop or stretch; display only',
                    padding_rgb=[244, 246, 247], page_width_inches=11.69, page_height_inches=8.27)
    print(f'[ATLAS GEOMETRY] {len(paths):,} ROI paths | mean W/H={mean:.4f} | common canvas={W}x{H} ({W / H:.4f}:1)',
          flush=True)
    return geometry


def roi_canvas(path, geometry):
    """Letterbox a full original ROI on an identical fixed-size raster canvas."""
    from PIL import Image, ImageOps
    W, H = geometry['canvas_width_px'], geometry['canvas_height_px']
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert('RGB')
    ow, oh = image.size;
    scale = min(W / ow, H / oh)
    rw, rh = min(W, max(1, round(ow * scale))), min(H, max(1, round(oh * scale)))
    resized = image.resize((rw, rh), Image.Resampling.LANCZOS)
    canvas = Image.new('RGB', (W, H), tuple(geometry['padding_rgb']))
    canvas.paste(resized, ((W - rw) // 2, (H - rh) // 2))
    # Nearest-integer pixel rounding is the only aspect-ratio approximation.
    need(abs(rw - ow * scale) <= .501 and abs(rh - oh * scale) <= .501, 'ROI contain geometry failed')
    return canvas


def atlas_page(case, seedrows, frames, data, review=False, synthetic=False, geometry=None):
    """Every ROI uses identical physical dimensions and an identical pixel canvas."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    need(geometry is not None, 'Atlas requires one dataset-wide geometry')
    figw, figh = geometry['page_width_inches'], geometry['page_height_inches']
    fig = plt.figure(figsize=(figw, figh), facecolor='white')
    fig.text(.047, .954, f'Fish {case.identity}  |  {case.category}', fontsize=18, fontweight='semibold',
             color='#243443')
    fig.text(.047, .916,
             f'{DISPLAY[case.source_session]} to {DISPLAY[case.query_session]}  /  {case.gap_days} days  /  fold {case.fold}  /  displayed seed {case.display_seed}',
             fontsize=11, color='#4B5563')
    fig.text(.953, .955, f'CASE {int(case.pdf_page) - 1:03d}', ha='right', fontsize=10, color='#4B5563')
    if review or synthetic: fig.text(.953, .916,
                                     'SYNTHETIC LAYOUT TEST' if synthetic else 'PROVISIONAL - archive review required',
                                     ha='right', fontsize=9, color=BAD_COLOR)
    selected = seedrows[seedrows.seed == case.display_seed].iloc[0]
    for i, m in enumerate(METHODS):
        color = PST_COLOR if m == 'PST' else CST_COLOR;
        left = .047 + i * .457
        ok = bool(selected['rank1_correct_' + m]);
        pred = selected['predicted_identity_' + m]
        fig.text(left, .871, f'{m}  |  five-frame score-fused decision', fontsize=11, fontweight='bold', color=color)
        fig.text(left, .844, f'Predicted {pred}  ({"correct" if ok else "incorrect"})', fontsize=10,
                 color=GOOD_COLOR if ok else BAD_COLOR)
        fig.text(left, .820,
                 f'M = {selected["centroid_margin_" + m]:+.4f}   |   F = {selected["identity_margin_" + m]:+.4f}   |   {int(case["pst_correct_seeds" if m == "PST" else "cst_correct_seeds"])}/3 seeds correct  |  {int(selected["frame_p_correct" if m == "PST" else "frame_c_correct"])}/5 images correct',
                 fontsize=9, color='#4B5563')
    fig.add_artist(Line2D([.047, .953], [.795, .795], transform=fig.transFigure, color='#D5DCE1', lw=.8))
    frames = frames.sort_values('query_path');
    need(len(frames) == 5 and frames.query_path.nunique() == 5, 'Case must contain five distinct shared query paths')
    x0 = .147;
    cellw = .154;
    gap = .009;
    maxh = .142
    ratio = geometry['canvas_aspect']
    # The axes have precisely the same *physical* W/H as the common canvas.
    # Never use adjustable='box' with the original varying image sizes.
    w = min(cellw, maxh * figh * ratio / figw);
    h = w * figw / (ratio * figh)
    row_centers = (.683, .476, .269)
    boxes = []
    for j, (_, r) in enumerate(frames.iterrows()):
        cx = x0 + j * (cellw + gap) + cellw / 2
        fig.text(cx, .773, f'Frame {j + 1}', ha='center', fontsize=9, color='#4B5563')
        for level, m in enumerate((None, 'PST', 'CST')):
            bottom = row_centers[level] - h / 2;
            left = cx - w / 2
            rel = r.query_path if m is None else r['top1_gallery_path_' + m]
            canvas = roi_canvas(actual_roi_path(data, rel), geometry)
            ax = fig.add_axes([left, bottom, w, h]);
            ax.set_facecolor('#F4F6F7')
            ax.imshow(canvas, aspect='auto', interpolation='none');
            ax.set_xticks([]);
            ax.set_yticks([])
            ok = None if m is None else bool(r['image_rank1_correct_' + m]);
            color = '#81909D' if ok is None else GOOD_COLOR if ok else BAD_COLOR
            for sp in ax.spines.values(): sp.set_visible(True);sp.set_color(color);sp.set_linewidth(1.4)
            if m is None:
                caption = f'ID {r.identity}'
            else:
                caption = f'ID {r["top1_identity_" + m]}  |  {"correct" if ok else "wrong"}'
            # Keep caption positions aligned across columns, not relative to the
            # varying unpadded image content. Physical image frames are equal.
            fig.text(cx, bottom - .019, caption, ha='center', fontsize=8.5, color=color, fontweight='medium')
            if m is not None: fig.text(cx, bottom - .039,
                                       f's = {r["top1_score_" + m]:.3f}  |  m = {r["image_margin_" + m]:+.3f}',
                                       ha='center', fontsize=8, color='#4B5563')
            boxes.append(ax.get_position().bounds)
    need(len(boxes) == 15 and all(abs(b[2] - w) < 1e-10 and abs(b[3] - h) < 1e-10 for b in boxes),
         'Atlas frames differ in physical size')
    for y, label, color in zip(row_centers, ['QUERY\n(same ROI)', 'PST\nimage top-1', 'CST\nimage top-1'],
                               ['#4B5563', PST_COLOR, CST_COLOR]):
        fig.text(.047, y, label, va='center', fontsize=11, fontweight='bold', color=color)
    fig.add_artist(Line2D([.047, .953], [.138, .138], transform=fig.transFigure, color='#D5DCE1', lw=.8))
    seed_text = '   |   '.join(
        f'{int(r.seed)}: {"C" if r.rank1_correct_PST else "W"} -> {"C" if r.rank1_correct_CST else "W"} ({r.centroid_margin_PST:+.3f}, {r.centroid_margin_CST:+.3f})'
        for _, r in seedrows.sort_values('seed').iterrows())
    fig.text(.047, .114, 'Across seeds (PST -> CST; M):  ' + seed_text, fontsize=9, color='#243443')
    fig.text(.047, .087,
             f'Fused recovery: {case.recovered}/3 seeds  |  both wrong: {case.persistent}/3  |  new CST error: {case.new_error}/3  |  near-zero M: {"yes" if case.near_zero else "no"}',
             fontsize=9, color='#243443')
    fig.text(.047, .061,
             's: top-1 image cosine; m: image margin; M: normalized-centroid margin (Fig. 6); F: native five-frame fused margin. C/W: correct/wrong.',
             fontsize=8, color='#59636D')
    fig.text(.047, .033,
             f'Uniform ROI canvas {geometry["canvas_width_px"]} x {geometry["canvas_height_px"]} px ({ratio:.3f}:1); original mean W/H {geometry["mean_original_aspect"]:.3f}:1. No crop/stretch.',
             fontsize=8, color='#59636D')
    fig.text(.953, .033, f'Page {int(case.pdf_page)}', fontsize=8, ha='right', color='#59636D')
    return fig


def export_retrieval_atlas(mi, mq, p, args, review=False, synthetic=False):
    import pandas as pd
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    out = p['output'] / 'retrieval_atlas';
    out.mkdir(parents=True, exist_ok=True)
    candidates, chosen, z = atlas_candidates(mi, mq, args)
    write_csv(out / 'all_identity_case_candidates.csv', candidates);
    write_csv(out / 'retrieval_atlas_index.csv', chosen)
    counts = candidates.groupby(['category', 'gap_days', 'source_session', 'query_session'], as_index=False).agg(
        available=('identity', 'size'), exported=('selected', 'sum'))
    write_csv(out / 'case_counts_by_pair.csv', counts)
    selected_cols = ['source_session', 'query_session', 'fold', 'identity', 'display_seed', 'pdf_page', 'category',
                     'near_zero', 'recovered', 'persistent', 'new_error', 'pst_correct_seeds', 'cst_correct_seeds',
                     'pst_mean_margin', 'cst_mean_margin', 'paired_mean_margin_delta', 'pst_mean_fused_margin',
                     'cst_mean_fused_margin', 'paired_mean_fused_margin_delta', 'margin_definition']
    write_csv(out / 'recovered_identity_index.csv', chosen.loc[chosen.recovered.gt(0), selected_cols])
    keycols = ['source_session', 'query_session', 'fold', 'identity']
    transition_fields = ['recovered', 'persistent', 'new_error', 'both_correct', 'frame_recovered', 'frame_persistent',
                         'frame_new_error']
    byfold = z.groupby(['source_session', 'query_session', 'seed', 'fold'], as_index=False).agg(
        n_fish=('identity', 'size'), **{x: (x, 'sum') for x in transition_fields})
    byfold['gap_days'] = [DAYS[t] - DAYS[s] for s, t in zip(byfold.source_session, byfold.query_session)]
    write_csv(out / 'identity_recovery_by_seed_fold_pair.csv', byfold)
    pair_rows = []
    for (s, t), g in candidates.groupby(['source_session', 'query_session']):
        row = dict(source_session=s, query_session=t, gap_days=DAYS[t] - DAYS[s], n_distinct_fish=len(g),
                   n_paired_seed_decisions=len(g) * len(SEEDS),
                   recovered_at_least_one_seed=int(g.recovered.gt(0).sum()),
                   recovered_all_three_seeds=int(g.recovered.eq(3).sum()),
                   both_wrong_at_least_one_seed=int(g.persistent.gt(0).sum()),
                   new_cst_error_at_least_one_seed=int(g.new_error.gt(0).sum()),
                   both_correct_all_three_seeds=int(g.both_correct.eq(3).sum()),
                   paired_seed_recoveries=int(g.recovered.sum()), paired_seed_persistent_errors=int(g.persistent.sum()),
                   paired_seed_new_cst_errors=int(g.new_error.sum()),
                   paired_seed_both_correct=int(g.both_correct.sum()),
                   frame_recoveries=int(g.frame_recovered.sum()), frame_persistent_errors=int(g.frame_persistent.sum()),
                   frame_new_cst_errors=int(g.frame_new_error.sum()))
        pair_rows.append(row)
    write_csv(out / 'identity_recovery_summary.csv', pd.DataFrame(pair_rows).sort_values('gap_days'))
    display = chosen[keycols + ['display_seed', 'pdf_page', 'category']].rename(columns={'display_seed': 'seed'})
    selected_frames = mq.merge(display, on=keycols + ['seed'], validate='many_to_one')
    need(len(selected_frames) == len(chosen) * 5, 'Atlas selected-frame count differs')
    geometry = atlas_geometry(p, selected_frames, synthetic=synthetic, override=getattr(args, 'atlas_aspect', None))
    write_json(out / 'atlas_frame_geometry.json', geometry)
    frame_index = selected_frames.copy();
    sizes = {}
    for field in ('query_path', 'top1_gallery_path_PST', 'top1_gallery_path_CST'):
        for rel in frame_index[field].unique():
            if rel not in sizes: sizes[rel] = roi_dimensions(actual_roi_path(p['data'], rel))
        frame_index[field + '_original_width'] = frame_index[field].map(lambda x: sizes[x][0])
        frame_index[field + '_original_height'] = frame_index[field].map(lambda x: sizes[x][1])
        frame_index[field + '_original_aspect'] = frame_index[field + '_original_width'] / frame_index[
            field + '_original_height']
    frame_index['atlas_canvas_width_px'] = geometry['canvas_width_px'];
    frame_index['atlas_canvas_height_px'] = geometry['canvas_height_px']
    write_csv(out / 'retrieval_atlas_frame_index.csv', frame_index.sort_values(['pdf_page', 'query_path']))
    seed_groups = {k: g for k, g in z.groupby(keycols, sort=False)}
    frame_groups = {k: g for k, g in mq.groupby(keycols + ['seed'], sort=False)}
    pdf = out / 'PST_CST_retrieval_atlas.pdf';
    tmp = out / 'PST_CST_retrieval_atlas.tmp.pdf'
    with plt.rc_context({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'font.size': 10}), PdfPages(tmp) as book:
        fig = plt.figure(figsize=(11.69, 8.27), facecolor='white')
        fig.text(.055, .91, 'PST / CST retrieval atlas', fontsize=25, fontweight='semibold', color='#243443')
        n_pairs = mi[['source_session', 'query_session']].drop_duplicates().shape[0]
        fig.text(.055, .862,
                 f'{len(chosen):,} fish-pair cases  |  {n_pairs} matched forward pairs  |  three training seeds',
                 fontsize=12, color='#4B5563')
        if review or synthetic: fig.text(.055, .823,
                                         'SYNTHETIC LAYOUT TEST' if synthetic else 'PROVISIONAL - archived metric reproduction requires review',
                                         color=BAD_COLOR, fontsize=11)
        fig.text(.055, .767, 'Selection and reading guide', fontsize=15, fontweight='semibold')
        lines = [(
                     'All fused-error fish-pairs are included.' if args.atlas_max_errors == 0 else f'Fused-error cases capped at {args.atlas_max_errors} per category and pair.') + ' No visual cherry-picking.',
                 'Consistent recovery: PST wrong and CST correct in all three seeds. Partial recovery: corrected in one or two seeds.',
                 'Persistent failure: both methods wrong in at least one seed, with no recovered seed. New CST failure: new error,',
                 'with no recovered or persistent seed. The per-seed counts preserve mixed outcomes.',
                 'Frame-only cases have correct fused decisions in all seeds, but at least one individual-image error.',
                 f'Up to {args.atlas_frame_cases} frame-only cases per category and {args.atlas_challenging} difficult correct cases per pair; unique fish per pair.',
                 f'Display seed: eligible near-zero cases first (seed priority {args.failure_seed}, then remaining seeds); otherwise closest margin.',
                 f'Near zero: absolute normalized-centroid margin of the erroneous fused decision (or either margin if both correct) <= {args.near_zero:g}.',
                 'Each page shows five identical query ROIs and the actual top-ranked gallery image for each method and frame.',
                 'Fused prediction uses the native five-query mean cosine scores; M is the normalized-centroid margin, F the native fused margin.',
                 f'Uniform ROI canvas: {geometry["canvas_aspect"]:.3f}:1 (mean original W/H {geometry["mean_original_aspect"]:.3f}:1). Full content preserved by padding.']
        for i, line in enumerate(lines): fig.text(.055, .721 - i * .0275, line, fontsize=9.6, color='#243443')
        fig.text(.055, .366, 'Available / exported fish-pair cases', fontsize=14, fontweight='semibold')
        agg = counts.groupby('category')[['available', 'exported']].sum()
        for i, cat in enumerate(candidates.category.drop_duplicates()):
            r = agg.loc[cat];
            fig.text(.055, .325 - i * .033, cat, fontsize=10);
            fig.text(.54, .325 - i * .033, f'{int(r.available):,} / {int(r.exported):,}', fontsize=10, ha='right')
        fig.text(.055, .052,
                 'Retrospective diagnostic; use the numerical audit and case index before selecting publication examples.',
                 fontsize=9, color='#59636D')
        book.savefig(fig, dpi=180);
        plt.close(fig)
        for i, (_, case) in enumerate(chosen.iterrows(), 1):
            k = tuple(case[c] for c in keycols)
            fig = atlas_page(case, seed_groups[k], frame_groups[k + (case.display_seed,)], p['data'], review, synthetic,
                             geometry)
            book.savefig(fig, dpi=220)
            if args.atlas_png:
                d = out / 'case_png';
                d.mkdir(exist_ok=True);
                fig.savefig(d / f'case_{i:04d}.png', dpi=300, facecolor='white')
            plt.close(fig)
            if i % 25 == 0: print(f'[ATLAS] {i}/{len(chosen)} cases', flush=True)
    os.replace(tmp, pdf)
    write_json(out / 'atlas_manifest.json',
               dict(pages=len(chosen) + 1, case_pages=len(chosen), review_required=review, synthetic=synthetic,
                    selection='near-zero eligible seeds first, then fixed seed order; otherwise closest eligible margin; all fused-error cases by default',
                    max_errors_per_category_pair=args.atlas_max_errors,
                    frame_cases_per_category_pair=args.atlas_frame_cases, challenging_per_pair=args.atlas_challenging,
                    near_zero_threshold=args.near_zero, margin_definition=CENTROID_MARGIN_DESCRIPTION,
                    frame_geometry=geometry,
                    pdf_sha256=sha256(pdf), index_sha256=sha256(out / 'retrieval_atlas_index.csv')))
    print(f'[ATLAS DONE] {len(chosen)} case pages: {pdf}', flush=True)
    return chosen


def reporting_v6(p, args, plan, step):
    """Render grouped Figure 6 and atlas only after the existing audits finish."""
    ids, ims, aud = collect_cache(p, plan);
    mi, mq = validate_matched(ids, ims, aud)
    review = bool(aud.archive_review_required.astype(str).str.lower().eq('true').any())
    r4root = p['output'] / 'R4_Fig6_stepwise';
    manifest = read_json(r4root / 'figure_manifest.json')
    review = review or bool(manifest['review_required'])
    # Compare runtime provenance across the initial and matched data as well.
    got = full_cache(p, plan[0]);
    need(got is not None, 'Missing matched cache')
    need(cache_runtime_signature(got[1]['runtime']) == cache_runtime_signature(manifest['runtime']),
         'Initial and matched runtime differ')
    root = p['output'];
    out = root / ('PROVISIONAL_REVIEW_REQUIRED' if review else 'publication_figures')
    out.mkdir(parents=True, exist_ok=True)
    fish = summarize(mi, mq, out, centroid=True)[0]
    initial = pd_read_stepwise(r4root / 'stepwise_identity_margins_seed_averaged.csv')
    grouped_stepwise_plot(initial, fish, out, args.near_zero)
    # Six-pair atlas, including the 63, 72 and 93-day matched comparisons.
    export_retrieval_atlas(mi, mq, {**p, 'output': out}, args, review)
    failure_manifest = export_failures(mi, mq, {**p, 'output': out}, args, review)
    write_json(root / 'V9_REPORT_MANIFEST.json',
               dict(status='REVIEW_REQUIRED' if review else 'WITHIN_ORIGINAL_ARCHIVE_BOUNDS',
                    adopted_cst=ADOPTED_CST, figure=str(out / 'Fig6_matched_stepwise_identity_margins.pdf'),
                    atlas=str(out / 'retrieval_atlas/PST_CST_retrieval_atlas.pdf'),
                    note=CAUTION, failure_case_manifest=failure_manifest, figure_margin=CENTROID_MARGIN_DESCRIPTION,
                    native_retrieval_margin=FUSED_MARGIN_DESCRIPTION, script_sha256=sha256(Path(__file__)),
                    figure_sha256=sha256(out / 'Fig6_matched_stepwise_identity_margins.pdf'),
                    atlas_sha256=sha256(out / 'retrieval_atlas/PST_CST_retrieval_atlas.pdf'),
                    case_index_sha256=sha256(out / 'retrieval_atlas/retrieval_atlas_index.csv')))


def pd_read_stepwise(path):
    import pandas as pd
    return pd.read_csv(path, dtype={'identity': str})


def reporting_self_test():
    import tempfile
    from types import SimpleNamespace
    import numpy as np
    import pandas as pd
    from PIL import Image, ImageDraw
    with tempfile.TemporaryDirectory() as d:
        out = Path(d)
        rng = np.random.default_rng(42)
        fish = [];
        initial = []
        for j, (fold, identity) in enumerate((f, i) for f in FOLDS for i in REFERENCE['roles'][str(f)]['test']):
            initial.append(
                dict(stage=1, fold=fold, identity=identity, n_seeds=3, centroid_margin=float(rng.normal(.22, .12))))
            for i, (_, s, t) in enumerate(R4_STAGES[1:], 2):
                a = float(rng.normal(.25 + .04 * i, .13));
                b = float(a + rng.normal(.04, .06));
                fish.append(
                    dict(source_session=s, query_session=t, fold=fold, identity=identity, PST=a, CST=b, n_seeds=3))
        table = grouped_stepwise_plot(pd.DataFrame(initial), pd.DataFrame(fish), out / 'figure');
        assert len(table) == 7 and table.n_fish.eq(311).all()
        # Actual temporary files, clearly synthetic placeholder imagery to test layout.
        data = out / 'synthetic_images';
        data.mkdir(exist_ok=True)
        for i in range(15):
            w, h = [(480, 156), (360, 210), (640, 130), (290, 250), (210, 360)][i % 5]
            im = Image.new('RGB', (w, h), (220, 229, 224));
            draw = ImageDraw.Draw(im);
            draw.ellipse((5, 20, w - 5, h - 10), fill=(160 + i * 3, 170, 155))
            for j in range(100):
                x = int(rng.integers(12, w - 12));
                y = int(rng.integers(25, h - 12));
                draw.ellipse((x, y, x + 3, y + 3), fill=(65, 80, 65))
            draw.text((10, 5), f'SYNTHETIC TEST IMAGE {i}', fill=(0, 0, 0));
            im.save(data / f'roi_{i}.png')
        ids = [];
        imgs = []
        for i, typ in enumerate(
                ['consistent', 'partial', 'persistent', 'new', 'frame_recovered', 'frame_wrong', 'correct']):
            for j, seed in enumerate(SEEDS):
                ok = \
                {'consistent': (0, 1), 'partial': (0, 1) if j == 1 else (1, 1), 'persistent': (0, 0), 'new': (1, 0),
                 'frame_recovered': (1, 1), 'frame_wrong': (1, 1), 'correct': (1, 1)}[typ]
                identity = f'240000{i}'
                meta = dict(source_session='S04', query_session='S07', fold=1, identity=identity, seed=seed)
                idr = {**meta}
                for k, method in enumerate(METHODS):
                    idr.update({f'rank1_correct_{method}': ok[k],
                                f'predicted_identity_{method}': identity if ok[k] else '9876543',
                                f'identity_margin_{method}': .009 * (1 if ok[k] else -1) * (k + 1),
                                f'centroid_margin_{method}': .015 * (1 if ok[k] else -1) * (k + 1),
                                f'query_centroid_norm_{method}': .6})
                ids.append(idr)
                for f in range(5):
                    row = {**meta, 'query_path': f'roi_{f}.png'}
                    image_ok = ok if typ not in ('frame_recovered', 'frame_wrong') else (
                        (0, 1) if typ == 'frame_recovered' else (0, 0)) if f == 0 else (1, 1)
                    for k, method in enumerate(METHODS):
                        row.update({f'image_rank1_correct_{method}': image_ok[k],
                                    f'top1_identity_{method}': identity if image_ok[k] else '9876543',
                                    f'top1_gallery_path_{method}': f'roi_{5 + 5 * k + f}.png',
                                    f'top1_score_{method}': .873,
                                    f'image_margin_{method}': .012 * (1 if image_ok[k] else -1)})
                    imgs.append(row)
        args = SimpleNamespace(failure_seed=42, near_zero=.02, atlas_max_errors=0, atlas_frame_cases=8,
                               atlas_challenging=6, atlas_png=False)
        mi = pd.DataFrame(ids);
        mq = pd.DataFrame(imgs)
        cases, chosen, z = atlas_candidates(mi, mq, args);
        assert len(chosen) == 7 and chosen.category.nunique() == 7
        assert chosen.loc[chosen.category == 'Partial recovery', 'display_seed'].iloc[0] == 123
        assert chosen.loc[chosen.category == 'Consistent recovery', 'recovered'].iloc[0] == 3
        assert chosen.loc[chosen.category == 'Frame-only recovery', 'recovered'].iloc[0] == 0
        export_retrieval_atlas(mi, mq, dict(output=out, data=data), args, synthetic=True)
        args.failure_cases_per_category = 12
        manifest = export_failures(mi, mq, dict(output=out, data=data), args, synthetic=True)
        need(manifest is not None and manifest['main_cases'] == 4, 'Expected four representative failure rows')
        selected = pd.read_csv(out / 'failure_cases/selected_failure_cases_93d.csv')
        need(selected.identity.is_unique, 'Failure report repeated fish')
        need(set(selected.category) == set(FAILURE_CATEGORIES), 'Missing synthetic error category')
        need((out / 'retrieval_atlas/PST_CST_retrieval_atlas.pdf').is_file(), 'Atlas PDF missing')
        need(len(pd.read_csv(out / 'retrieval_atlas/retrieval_atlas_frame_index.csv')) == 35,
             'Incorrect selected frame index')
        geo = read_json(out / 'retrieval_atlas/atlas_frame_geometry.json')
        need(geo['n_roi_paths'] == 15, 'Synthetic geometry population mismatch')
        first = chosen.iloc[0];
        k = (first.source_session, first.query_session, first.fold, first.identity)
        sub = z[(z.identity == first.identity) & (z.source_session == first.source_session) & (
                    z.query_session == first.query_session)]
        ff = mq[(mq.identity == first.identity) & (mq.seed == first.display_seed)]
        fig = atlas_page(first, sub, ff, data, synthetic=True, geometry=geo)
        boxes = [a.get_position().bounds for a in fig.axes];
        need(len(boxes) == 15, 'Expected 15 equal ROI canvases')
        need(all(abs(b[2] - boxes[0][2]) < 1e-10 and abs(b[3] - boxes[0][3]) < 1e-10 for b in boxes),
             'Atlas axes are not equal')
        for a in fig.axes: need(a.images[0].get_array().shape[:2] == (geo['canvas_height_px'], geo['canvas_width_px']),
                                'Raster canvases differ')
        import matplotlib.pyplot as plt
        plt.close(fig)
        print(
            '[SELF-TEST PASS] V6 seven-box jitter plot, all recovery categories, mixed-aspect ROI padding, equal axes, actual image PDF and frame index.')
        preview = os.environ.get('P08_SYNTHETIC_PREVIEW_DIR')
        if preview:
            import shutil
            dest = Path(preview);
            dest.mkdir(parents=True, exist_ok=True)
            for f in (out / 'figure').glob('*'): shutil.copy2(f, dest / f.name)
            for f in (out / 'retrieval_atlas').glob('*'):
                if f.is_file(): shutil.copy2(f, dest / f.name)
            for f in (out / 'failure_cases').glob('*'):
                if f.is_file(): shutil.copy2(f, dest / f.name)


def paired_reporting_self_test():
    import tempfile
    import pandas as pd
    import numpy as np
    ids = [];
    images = [];
    aud = []
    for source, target in PAIRS:
        for seed in SEEDS:
            for fold in FOLDS:
                for method in METHODS:
                    aud.append(dict(method=method, seed=seed, fold=fold, source_session=source, query_session=target))
                    for j, identity in enumerate(REFERENCE['roles'][str(fold)]['test']):
                        margin = .04 + .002 * j - .001 * fold + (.02 if method == 'CST' else 0)
                        qnorm = .7 if method == 'PST' else .8
                        row = dict(method=method, seed=seed, fold=fold, source_session=source, query_session=target,
                                   identity=identity,
                                   n_query_frames=5, n_gallery_identities=311, gallery_path_hash=f'{source}-g',
                                   query_path_hash=f'{target}-{fold}-q',
                                   identity_margin=margin * qnorm, centroid_margin=margin, query_centroid_norm=qnorm,
                                   rank1_correct=1)
                        ids.append(row)
                        for k in range(5): images.append(
                            dict(**row, query_path=f'{target}/support/{identity}/{k}.png', image_margin=margin,
                                 image_rank1_correct=1))
    mi, mq = validate_matched(pd.DataFrame(ids), pd.DataFrame(images), pd.DataFrame(aud))
    with tempfile.TemporaryDirectory() as d:
        out = Path(d);
        f, s = summarize(mi, mq, out);
        c, t = summarize(mi, mq, out, centroid=True)
        need(len(f) == len(c) == 1866 and len(s) == len(t) == 6, 'Dual-margin six-pair aggregation failed')
        need(t.n_fish.eq(311).all() and np.allclose(t.paired_delta, .02), 'Centroid fold-paired statistics incorrect')
        need(not np.allclose(s.paired_delta, t.paired_delta), 'Fused/centroid summaries were conflated')
        need(t.PST_rank1_error_seed_decisions.eq(0).all() and t.CST_rank1_error_seed_decisions.eq(0).all(),
             'Decision counts incorrect')
        need((out / 'matched_centroid_margin_table.tex').is_file() and (
                    out / 'matched_identity_margin_table.tex').is_file(), 'Missing separate LaTeX tables')
    print(
        '[SELF-TEST PASS] Full synthetic six-pair matched populations: 11,196 identity rows, 55,980 image rows; both margin summaries and fold statistics.')


def nature_cache_reuse_self_test():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = dict(root=Path(d), output=Path(d) / 'v9', previous_v6_cache=Path(d) / 'v6')
        p['output'].mkdir();
        row = dict(key='CST/42/1/S04', method='CST', seed=42, fold=1, source_session='S04', targets=['S05'],
                   expected_sha256='a' * 64)
        folder = cache_dir({**p, 'output': p['previous_v6_cache']}, row);
        folder.mkdir(parents=True)
        for name in ('identity_margins.csv', 'image_margins_and_matches.csv'):
            (folder / name).write_text('identity_margin,centroid_margin,query_centroid_norm\n.1,.2,.5\n',
                                       encoding='utf-8')
        (folder / 'metric_reproduction.csv').write_text(
            'method,seed,fold,source_session,query_session,checkpoint_sha256,archive_review_required\nCST,42,1,S04,S05,' + 'a' * 64 + ',False\n',
            encoding='utf-8')
        runtime = dict(script_sha256=VERIFIED_V6_V8_SHA256[0], protocol=PROTOCOL, device='cuda:0',
                       collect_archive_drift=True)
        marker = dict(key=row['key'], reference_id=REFERENCE_ID, checkpoint_sha256=row['expected_sha256'],
                      runtime=runtime,
                      files={name: sha256(folder / name) for name in
                             ('identity_margins.csv', 'image_margins_and_matches.csv', 'metric_reproduction.csv')})
        write_json(folder / 'complete.json', marker)
        before = {x.name: sha256(x) for x in folder.iterdir()}
        got = full_cache(p, row, dict(runtime, script_sha256=sha256(Path(__file__))))
        need(got is not None and got[0] == folder, 'Verified historical cache was not reused')
        need(before == {x.name: sha256(x) for x in folder.iterdir()}, 'Historical cache was modified')
        write_json(folder / 'complete.json', dict(marker, runtime=dict(runtime, script_sha256='0' * 64)))
        need(full_cache(p, row) is None, 'Unknown historical source hash accepted')
        write_json(folder / 'complete.json', marker)
        (folder / 'identity_margins.csv').write_text('corrupt\n', encoding='utf-8')
        need(full_cache(p, row) is None, 'Corrupted historical cache accepted')
    print(
        '[SELF-TEST PASS] Exact V6-V8 historical cache reuse, read-only source, unknown hash and corrupt cache rejection.')


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--mode',
                    choices=('plan', 'audit', 'all', 'plot', 'failure-plot', 'stepwise', 'stepwise-plot', 'self-test'),
                    default=MODE)
    ap.add_argument('--project-root', '--project_root', default=str(PROJECT_ROOT))
    ap.add_argument('--pst-root', default=None)
    ap.add_argument('--study8-root', default=None)
    ap.add_argument('--study8-test-root', default=None,
                    help='Optional original V3 detailed test output for exact prediction audit; default standard folder')
    ap.add_argument('--data-root', '--dataset_dir', default=None)
    ap.add_argument('--output-dir', '--output_dir', default=None)
    ap.add_argument('--device', default=DEVICE)
    ap.add_argument('--reuse-v2-dir', help='Legacy V2 directory to protect from writes; not reused for new margin')
    ap.add_argument('--no-reuse-v2', action='store_true', help='Deprecated: V6 never reuses legacy caches')
    ap.add_argument('--reuse-v3-dir', help='Legacy V3 directory to protect from writes; not reused for new margin')
    ap.add_argument('--no-reuse-v3', action='store_true', help='Deprecated: V6 never reuses legacy caches')
    ap.add_argument('--reuse-v6-dir',
                    help='Read-only completed V6/V7/V8 cache directory (default: original v6 output folder)')
    ap.add_argument('--reuse-v4-dir', help='Legacy V4 directory to protect from writes; not reused for new margin')
    ap.add_argument('--no-reuse-v4', action='store_true')
    ap.add_argument('--atlas-max-errors', type=int, default=0,
                    help='Maximum fused-error cases per category and pair; 0 includes all')
    ap.add_argument('--atlas-frame-cases', type=int, default=8, help='Maximum frame-only cases per category and pair')
    ap.add_argument('--atlas-challenging', type=int, default=6,
                    help='Maximum additionally difficult correct cases per pair')
    ap.add_argument('--atlas-png', action='store_true', help='Also export each atlas case as a 300-dpi PNG')
    ap.add_argument('--failure-cases-per-category', type=int, default=12,
                    help='Maximum distinct fish per error category in the compact multi-page selection report; primary figure uses at most four cases')
    ap.add_argument('--atlas-aspect', type=float, default=None,
                    help='Optional common W/H canvas ratio; default arithmetic mean of all archived ROI path entries. Original ROI is always contained without crop or stretching.')
    ap.add_argument('--legacy-figures', action='store_true',
                    help='Also regenerate previous six-panel and short retrieval plots')
    ap.add_argument('--collect-archive-drift', action='store_true',
                    help='Collect all finite archive deviations, repeat flagged evaluations, and quarantine figures if review is required. All provenance and within-run checks remain mandatory.')
    ap.add_argument('--allow-bounded-reproduction', action='store_true',
                    help='Explicitly accept diagnostic aggregate drift of <=0.2 pp mAP5 and <=1 net correct decision per Rank-1 metric/row, never a new published result')
    args = ap.parse_args()
    need(min(args.atlas_max_errors, args.atlas_frame_cases, args.atlas_challenging) >= 0,
         "Atlas counts must be nonnegative")
    need(args.failure_cases_per_category >= 1, 'Failure cases per category must be positive')
    need(args.atlas_aspect is None or (math.isfinite(args.atlas_aspect) and .25 <= args.atlas_aspect <= 12),
         'Atlas aspect override must be in [0.25,12]')
    args.failure_seed = FAILURE_SEED;
    args.near_zero = FAILURE_NEAR_ZERO
    if len(sys.argv) == 1:
        args.collect_archive_drift = True  # default PyCharm action collects and quarantines unapproved drift
        args.pst_root = str(PST_ROOT);
        args.study8_root = str(STUDY8_ROOT);
        args.study8_test_root = str(STUDY8_TEST_ROOT);
        args.data_root = str(DATA_ROOT);
        args.output_dir = str(OUTPUT_DIR)
    return args


def main():
    args = parse_args()
    if args.mode == 'self-test': self_test();r4_self_test();cache_compatibility_self_test();nature_cache_reuse_self_test();paired_reporting_self_test();reporting_self_test();return
    p = paths(args);
    plan = checkpoint_plan(p);
    step = [] if args.mode == 'failure-plot' else r4_plan(p, plan)
    initial = [r for r in step if r.get('initial_teacher')]
    union = plan + initial
    for k, v in p.items(): print(f'{k:>14}: {v}', flush=True)
    print('ADOPTED CST:', ADOPTED_CST, '| no training | August normalized-centroid margin + native score-fusion margin',
          flush=True)
    print('[V9 CACHE] Verified V6-V8 dual-margin caches are reusable, read-only; V2-V5 lack centroid norms.',
          flush=True)
    print('[CAUTION]', CAUTION, flush=True)
    if args.mode == 'plan':
        for r in union: print(('FOUND' if r['checkpoint'].is_file() else 'MISSING'), r['key'], r['checkpoint'])
        print('Found', sum(r['checkpoint'].is_file() for r in union),
              '/ 105 unique checkpoints; R4 alone uses 60; no inference', flush=True);
        return
    safe_output(p)
    import fcntl
    with (p['output'] / '.analysis.lock').open('a') as lockfile:
        try:
            fcntl.flock(lockfile, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another analysis process is using the output directory')
        if args.mode == 'failure-plot':
            print('[FAILURE PLOT ONLY] No model inference; hash-verified completed V6-V9 matched caches.', flush=True)
            validate_dataset(p)
            ids, ims, aud = collect_cache(p, plan);
            mi, mq = validate_matched(ids, ims, aud)
            review = bool(aud.archive_review_required.astype(str).str.lower().eq('true').any())
            out = p['output'] / ('PROVISIONAL_REVIEW_REQUIRED' if review else 'publication_figures')
            write_csv(p['output'] / 'metric_reproduction_audit.csv', aud)
            export_failures(mi, mq, {**p, 'output': out}, args, review)
            return
        if args.mode in ('plot', 'stepwise-plot'):
            print('[PLOT ONLY] Uses completed hash-verified diagnostic caches; no model inference.', flush=True)
            validate_dataset(p)
            if args.mode == 'plot':
                finalize(p, args, plan)
                if not all(r4_cache(p, r) is not None for r in step):
                    print('[R4] Missing four-stage caches. Run --mode stepwise --collect-archive-drift to add them.',
                          flush=True);
                    return
            r4_finalize(p, step)
            if args.mode == 'plot': reporting_v6(p, args, plan, step)
            return
        selected = step if args.mode == 'stepwise' else union
        audit(p, selected)
        import pandas as pd
        write_csv(p['output'] / 'checkpoint_plan.csv',
                  pd.DataFrame([{k: v for k, v in r.items() if k != 'stage'} for r in selected]))
        if args.mode == 'audit': print('[AUDIT COMPLETE] No inference performed.');return
        B, R = init_runtime(args, p)
        with evaluation_runtime(B, R, selected[0], benchmark=False):
            state = runtime_state(R)
        runtime = dict(script_sha256=sha256(Path(__file__)), protocol=PROTOCOL, device=str(R.DEVICE_OBJ),
                       settings=state,
                       versions=REFERENCE['versions'], fast_s8=bool(R.FAST_S8), data_root=str(p['data']),
                       cst_test_root=str(p['cst_test']),
                       allow_bounded_reproduction=bool(args.allow_bounded_reproduction),
                       collect_archive_drift=bool(args.collect_archive_drift))
        write_json(p['output'] / 'run_metadata.json', dict(reference_id=REFERENCE_ID, paths=p, runtime=runtime,
                                                           archived_reference_hashes=REFERENCE['source_files_sha256'],
                                                           historical_primary=REFERENCE['historical_selection'][
                                                               'primary'],
                                                           adopted_cst=ADOPTED_CST, caution=CAUTION,
                                                           archive_versions=REFERENCE['archived_versions'], seeds=SEEDS,
                                                           folds=FOLDS, pairs=PAIRS, r4_stages=R4_STAGES,
                                                           figure_margin=CENTROID_MARGIN_DESCRIPTION,
                                                           native_retrieval_margin=FUSED_MARGIN_DESCRIPTION))
        if args.mode == 'all':
            start = time.monotonic()
            for i, row in enumerate(plan, 1):
                print(f'\n[{i}/90] {row["key"]} | {time.monotonic() - start:.1f} s elapsed', flush=True)
                if full_cache(p, row, runtime) is None:
                    evaluate_checkpoint(B, R, p, args, row, runtime)
                else:
                    print('[REUSE VERIFIED MATCHED CACHE]', row['key'], flush=True)
                write_json(p['output'] / 'progress.json',
                           dict(completed_checkpoints=i, total_checkpoints=90, protocol=PROTOCOL,
                                adopted_cst=ADOPTED_CST))
            finalize(p, args, plan)
        run_stepwise(B, R, p, args, step, runtime)
        if args.mode == 'all': reporting_v6(p, args, plan, step)


if __name__ == '__main__':
    main()