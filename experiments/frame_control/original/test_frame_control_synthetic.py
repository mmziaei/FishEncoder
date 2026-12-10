import sys, tempfile, types
from pathlib import Path
import numpy as np, cv2, pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_automatic_frame_control as m
# Geometry: orientation stable under cyclic permutations and reverse ordering.
a=types.SimpleNamespace(eye_min_long=.30,eye_max_long=1.10,eye_min_cross=-.60,eye_max_cross=1.50)
p=np.array([[80,50],[180,50],[180,90],[80,90]],np.float32)
for poly in (p,np.roll(p,1,axis=0),p[::-1]):
    g=m.geometry(poly)
    assert np.allclose(g[1],[1,0]) and g[3]==100 and g[4]==40
    def e(i,x,y): return dict(index=i,center=np.array([x,y],np.float32),confidence=.9,cls=0,bbox=[x-2,y-2,x+2,y+2])
    assert m.associate_eyes([g],[e(1,70,95)],a)[0][0][0]=='left'
    assert m.associate_eyes([g],[e(1,190,95)],a)[0][0][0]=='right'
    assert m.associate_eyes([g],[e(1,70,95),e(2,190,95)],a)[0][0][0]=='ambiguous_eye'
    assert m.associate_eyes([g,g],[e(1,70,95)],a)[0][0][0]=='ambiguous_eye'
    assert m.associate_eyes([g],[],a)[0][0][0]=='no_eye'
    assert m.associate_eyes([g],[e(1,130,95)],a)[0][0][0]=='no_eye'
    assert m.warp(np.zeros((150,240,3),np.uint8),g).shape==(40,100,3)
# full evaluate with fake detectors and embedding engine: 12 frames, 2 groups at 4fps, then right and no detections
with tempfile.TemporaryDirectory() as td:
    root=Path(td); vdir=root/'videos'; vdir.mkdir(); path=vdir/'test.mp4'
    w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),4,(240,150)); assert w.isOpened()
    for _ in range(12): w.write(np.zeros((150,240,3),np.uint8))
    w.release()
    files=[]
    for name in ('obb.pt','eye.pt','reid.pt'):
        f=root/name; f.write_text('mock'); files.append(f)
    args=m.parser().parse_args(['--videos',str(vdir),'--output',str(root/'out'),'--obb-model',str(files[0]),'--eye-model',str(files[1]),'--reid-model',str(files[2]),'--repo-root',str(root),'--gallery-root',str(root)])
    m.detector=lambda a:None; m.eye_detector=lambda a:None
    c=[0]
    def detect(model,frame,a):
        c[0]+=1
        return [(p,.8,0)] if c[0]<12 else []
    m.detections=detect
    m.detect_eyes=lambda model,frame,a: [e(1,70 if c[0]<=10 else 190,95)] if c[0]<12 else []
    class MockReID:
        def __init__(self,a,out): self.torch=types.SimpleNamespace(__version__='mock')
        def embed(self,crops): return list(range(len(crops)))
        def single(self,e): return ('2411452' if c[0]!=3 else '0000000',.85,.1,'gallery.jpg','2411452',np.array([.8,.2]))
        def fuse(self,rows): return '2411452',.8,.6
    m.ReID=MockReID; sys.modules['ultralytics']=types.SimpleNamespace(__version__='mock')
    m.evaluate(args)
    df=pd.read_csv(root/'out'/'reviewer_table.csv'); row=df[df.video=='ALL'].iloc[0]
    assert row.frames==12 and row.accepted_left_rois==10 and row.image_known_set_hits==9 and row.fusion_groups==2 and row.fusion_known_set_hits==2
    assert row.frame_acceptance_pct==100*10/12
    assert not (root/'out'/'INCOMPLETE').exists()
    assert len(pd.read_csv(root/'out'/'eye_detections.csv'))==11
    assert (root/'out'/'videos'/'000_test_annotated.mp4').is_file()
    print('PASS: synthetic geometry, 12-frame integration, rejection, two five-frame groups, summaries and video.')
