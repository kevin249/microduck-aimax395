"""S1 静态 CAD 干涉检查（球窝踝 + 防转杆）。无物理求解、策略推理或训练。"""
from collections import Counter
import itertools, csv, json, io, tarfile
import sys
from pathlib import Path
import fcl
import numpy as np
import trimesh as tm
V3DIR = Path(__file__).resolve().parents[1] / 'mozi_v3'
if str(V3DIR) not in sys.path:
    sys.path.insert(0, str(V3DIR))
from states import samples, rotate, leg, V2, SRC
import s1_design as D
from linkage import grid

K = D.K


def bvh(m):
    a = fcl.BVHModel()
    a.beginModel(len(m.vertices), len(m.faces))
    a.addSubModel(np.asarray(m.vertices), np.asarray(m.faces, dtype=np.int32))
    a.endModel()
    return fcl.CollisionObject(a)


def move(ob, mat):
    ob.setTransform(fcl.Transform(np.ascontiguousarray(mat[:3, :3]), np.ascontiguousarray(mat[:3, 3])))


def touch(a, b):
    return fcl.collide(a, b, fcl.CollisionRequest(num_max_contacts=1), fcl.CollisionResult()) > 0


def matrices(p, r):
    n = len(p)

    def mat(R, x=None):
        t = np.tile(np.eye(4), (n, 1, 1))
        t[:, :3, :3] = R
        if x is not None:
            t[:, :3, 3] = x
        return t

    rp = rotate('y', p)
    rx = rotate('x', r)
    out = {'calf': mat(np.eye(3)), 'foot': mat(rp @ rx)}
    for sign, side in [(1, 'plus'), (-1, 'minus')]:
        a = K.solve(p, r, sign)
        u = K.upper(a, sign)
        b = K.lower(p, r, sign)
        out['arm_' + side] = mat(rotate('x', a if sign == 1 else np.pi - a), [-12, sign * K.y, K.z])
        w = (u - b) / K.length
        x = np.stack([w[:, 2], np.zeros(n), -w[:, 0]], 1)
        x /= np.linalg.norm(x, axis=1)[:, None]
        out['rod_' + side] = mat(np.stack([x, np.cross(w, x), w], axis=-1), b)
    A = np.stack([D.ANTI_A * np.cos(p), np.zeros(n), -D.ANTI_A * np.sin(p)], 1)
    C = np.tile([0., D.ANTI_B, 0.], (n, 1))
    w = (C - A) / D.ANTI_L
    x = np.stack([w[:, 2], np.zeros(n), -w[:, 0]], 1)
    x /= np.linalg.norm(x, axis=1)[:, None]
    out['anti'] = mat(np.stack([x, np.cross(w, x), w], axis=-1), A)
    return out


class Check:
    def __init__(self, side):
        self.items = D.pieces(side)
        self.parts = {i.name: bvh(i.solid) for i in self.items}
        self.merged = {}
        self.split = {}
        for i in self.items:
            self.split.setdefault(i.group, []).append(i)
        for k, items in self.split.items():
            self.merged[k] = bvh(tm.util.concatenate([i.solid for i in items]))
        excl = {('foot', 'rod_plus'), ('foot', 'rod_minus'),
                ('arm_plus', 'rod_plus'), ('arm_minus', 'rod_minus'),
                ('calf', 'anti'), ('foot', 'anti')}
        self.pairs = [(a, b) for a, b in itertools.combinations(self.merged, 2)
                      if (a, b) not in excl and (b, a) not in excl]
        self.extra = []
        for s in ('plus', 'minus'):
            self.extra.extend([('rod_' + s, 'base_pin_' + s), ('rod_' + s, 'top_pin_' + s)])
            for j in ['rod_' + s, 'end0_' + s, 'end1_' + s]:
                self.extra.extend([(j, 'deck'), (j, 'arm_' + s)])
        for j in ['anti_rod', 'anti_end0', 'anti_end1']:
            for k in ['carrier', 'cowl', 'ring', 'servo_plus', 'servo_minus',
                      'coupler_plus', 'coupler_minus', 'deck', 'tread', 'ball_stud']:
                self.extra.append((j, k))
        self.byname = {i.name: i.group for i in self.items}
        self.thigh = bvh(tm.load_mesh(SRC / (side + '_hip_yaw.STL')).apply_scale(1000))

    def set(self, mats, i):
        for k, o in self.merged.items():
            move(o, mats[k][i])

    def internal(self, mats, i, verbose=False):
        self.set(mats, i)
        hits = []
        for a, b in self.pairs:
            if touch(self.merged[a], self.merged[b]):
                if verbose:
                    for u, v in itertools.product(self.split[a], self.split[b]):
                        move(self.parts[u.name], mats[a][i])
                        move(self.parts[v.name], mats[b][i])
                        if touch(self.parts[u.name], self.parts[v.name]):
                            hits.append(u.name + '/' + v.name)
                else:
                    hits.append(a + '/' + b)
        for k in {n for pair in self.extra for n in pair}:
            move(self.parts[k], mats[self.byname[k]][i])
        for a, b in self.extra:
            if touch(self.parts[a], self.parts[b]):
                hits.append(a + '/' + b)
        return hits


if __name__ == '__main__':
    q = Check('right')
    mats = matrices(np.array([0.]), np.array([0.]))
    print('home internal', q.internal(mats, 0, True))
    print('extra', [(a, b) for a, b in q.extra if touch(q.parts[a], q.parts[b])])
