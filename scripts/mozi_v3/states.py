"""仅解析既有 V2 数据，在 CAD 中重建关节位姿，单位 mm。"""
import io
from pathlib import Path
import tarfile
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
V2=ROOT/'runs/mozi-shell-concept/V2'
OUT=V2.parent/'V3'
SRC=ROOT/'.upstream/mozi_rl/model/meshes'


def samples():
    with tarfile.open(V2/'validation/v2-raw-trajectories.tar') as src:
        for name in ('v2_91001','v2_91002','v2_91003','action_v2_turn_L_91001',
                     'action_v2_turn_R_91001','action_v2_stop_paceR_91001','jump_v2_repaired'):
            with np.load(io.BytesIO(src.extractfile(name+'.npz').read())) as f:
                yield name,f['poses']


def rotate(axis,a):
    return Rotation.from_euler(axis,np.asarray(a)[...,None]).as_matrix()


def leg(q,side):
    # 原机左右膝系的内侧偏移在新小腿中抵消。
    start=11 if side==-1 else 20
    hip,lateral,yaw,knee,p,r=q[:,start:start+6].T
    R=rotate('y',hip)
    base=np.array([23.68,28.5*side,-49.399])+R@[14.5,20*side,-8.5]
    R=R@rotate('x',lateral)
    base+=R@[-14.5,0,-22.5]
    R=R@rotate('z',yaw)
    base+=R@[0,0,-40.5]
    R=R@rotate('y',knee)
    return base+R@[0,0,-60],R,knee,p,r
