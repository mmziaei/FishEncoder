"""Print explicit, isolated native-driver commands; never execute them.

The full archive is required for checkpoint-dependent runs. This interface is a
command generator, not a new experiment or a change to any selection lock.
"""
import argparse
from pathlib import Path
import shlex
import sys
from .common import ROOT, need


def overlaps(a,b):
    return a==b or a in b.parents or b in a.parents


def build(archive,data,work,device,jobs,gpu_index,legacy,phase):
    archive,data,work=map(lambda p:Path(p).expanduser().resolve(),(archive,data,work))
    need(not any(overlaps(work,p) for p in (ROOT,archive,data)), 'Choose a separate work root outside both repositories and data')
    need(jobs>=1,'Jobs must be positive')
    need(phase in ('plan','train','test'),'Unsupported phase')
    legacy=Path(legacy).expanduser().resolve() if legacy else archive.parent/'V5CT_V02FAUG/outputs/encoder_ablation_causal_saturation_aware_v2'
    prior=archive/'outputs/reviewer_three_seeds_parallel'
    five=archive/'outputs/distillation_five_studies_v2'
    seven=archive/'outputs/distillation_two_studies_v3'
    eight=archive/'outputs/study8_cst_refinement_v1'
    py=sys.executable
    # Use the original project for drivers that discover dependencies by root-relative paths.
    rootargs=['--root',str(archive),'--data-root',str(data),'--device',device]
    def command(script,args):return [py,str(archive/script),*map(str,args)]
    mode={'plan':'plan','train':'train_validate','test':'test'}[phase]
    commands={
      'pst-and-original-controls':command('parallel_reviwer.py',[phase,'--data-root',data,'--out',work/'reviewer_three_seeds_parallel','--jobs',jobs,'--workers',2,'--threads',1,'--eval-workers',0,'--cache-gib',3,'--gpu-index',gpu_index,'--device',device]),
      'distillation-five':command('run_distillation_study.py',[mode,*rootargs,'--previous-out',prior,'--out',work/'distillation_five_studies_v2','--jobs',jobs]),
      'distillation-two':command('run_distillation_two_studies.py',[mode,*rootargs,'--previous-out',prior,'--five-study-out',five,'--out',work/'distillation_two_studies_v3','--jobs',jobs]),
      'encoder-ablation':command('run_encoder_selection_three_seeds_v2.py',['--mode',mode,*rootargs,'--prior-root',prior,'--legacy-root',legacy,'--out',work/'encoder_selection_three_seeds_v2','--jobs',jobs,'--gpu-index',gpu_index]),
      'external-resnet':command('run_external_reid_three_seeds.py',['--mode',mode,*rootargs,'--out',work/'external_reid_three_seeds_v1','--profile','core','--upstream',archive/'external/reid-strong-baseline','--weights',archive/'external/pretrained/resnet50-19c8e357.pth','--upstream-commit','3da7e6f03164a92e696cb6da059b1cd771b0346d','--jobs',jobs]),
      'checkpoint-sensitivity':command('run_r5_m2_plateau_sensitivity.py',['--mode',phase,*rootargs,'--out',work/'r5_m2_plateau_sensitivity_s03','--jobs',jobs,'--gpu-index',gpu_index,'--every',1]),
    }
    if phase!='test':
        commands['study8-validation']=command('run_study8_cst_refinement.py',[mode,*rootargs,'--previous-out',prior,'--study7-out',seven,'--base-runner',archive/'run_distillation_two_studies.py','--out',work/'study8_cst_refinement_v1','--jobs',jobs])
    if phase!='train':
        # Original V3 historical selection remains unchanged; do NOT call it a new adopted-only test.
        commands['study8-historical-locked-test']=command('run_study8_locked_test_v3.py',['--mode',phase,*rootargs,'--study8-root',eight,'--output',work/'study8_cst_refinement_test_v1'])
    return commands


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive-root',required=True,type=Path)
    p.add_argument('--data-root',required=True,type=Path)
    p.add_argument('--work-root',required=True,type=Path)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--gpu-index',default='0')
    p.add_argument('--jobs',type=int,default=2)
    p.add_argument('--legacy-root',type=Path)
    p.add_argument('--phase',choices=('plan','train','test'),default='plan')
    p.add_argument('--study',help='Only print one named study')
    a=p.parse_args()
    commands=build(a.archive_root,a.data_root,a.work_root,a.device,a.jobs,a.gpu_index,a.legacy_root,a.phase)
    if a.study:
        need(a.study in commands,'Unknown/inapplicable study: '+a.study+'; available: '+', '.join(commands))
        commands={a.study:commands[a.study]}
    print('# COMMANDS ONLY. Nothing has been launched. Review prerequisites and source contracts first.')
    print('# Native runners use archived dependencies, not outputs from the other printed commands.')
    print('# New fits and new tests are OPTIONAL; never run merely to reproduce the archived tables.')
    print('# Historical V3 is not an adopted-only test. No bounded-reproduction override is supplied.')
    for name,args in commands.items():
        print('\n# '+name+'\n'+shlex.join(args))

if __name__=='__main__':main()
