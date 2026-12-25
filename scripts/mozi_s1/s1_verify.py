"""S1 静态 CAD 干涉、闭合与摆角检查。仅使用归档位姿。"""
import sys
from pathlib import Path
V3DIR = Path(__file__).resolve().parents[1] / 'mozi_v3'
if str(V3DIR) not in sys.path:
    sys.path.insert(0, str(V3DIR))
from collections import Counter
import itertools, csv, json, time
import numpy as np
import trimesh as tm
from s1_audit import *
from states import leg, samples
from linkage import grid
import s1_design as D

K = D.K
OUT = D.OUT


def setup(side):
    c = Check(side)
    # 沿用的膝部安装耳与原大腿的轴孔、紧固件存在共面，单独排除该局部。
    below = c.items[0].solid.slice_plane([0, 0, 50.19], [0, 0, -1])
    c.lower = bvh(tm.util.concatenate([below] + [i.solid for i in c.split['calf'][1:]]))
    return c


def properties(p, r):
    angles = K.inverse(p, r)
    assert np.all(np.isfinite(angles))
    J = K.jacobian(p, r)
    mis = []
    errors = []
    for j, s in enumerate((1, -1)):
        w = K.upper(angles[:, j], s) - K.lower(p, r, s)
        errors.append(np.abs(np.linalg.norm(w, axis=1) - K.length))
        x = (rotate('y', p) @ rotate('x', r)) @ K.pin(s)
        mis.append(np.degrees(np.arcsin(np.abs(np.stack([w[:, 0], np.sum(w * x, axis=1)], 1)) / K.length)))
    A = np.stack([D.ANTI_A * np.cos(p), np.zeros(len(p)), -D.ANTI_A * np.sin(p)], 1)
    C = np.tile([0., D.ANTI_B, 0.], (len(p), 1))
    anti_err = np.abs(np.linalg.norm(C - A, axis=1) - D.ANTI_L)
    tilt = np.degrees(np.arccos(np.clip(np.cos(p) * np.cos(r), -1, 1)))
    return np.column_stack([np.degrees(np.stack([p, r], 1)), np.degrees(angles - K.zero),
                            np.maximum(*mis), np.linalg.cond(J), np.maximum(*errors),
                            np.linalg.det(J), anti_err, tilt])


HEADER = ('来源 帧序号 侧 俯仰度 横滚度 正侧摇臂增量度 负侧摇臂增量度 上球头偏摆度 下球头偏摆度 '
          '条件数 杆长残差毫米 雅可比行列式 防转杆残差毫米 踝倾角度 本腿相交 跨腿相交').split()


def run(limit=None, workers_out=True):
    OUT.mkdir(parents=True, exist_ok=True)
    cases = {}
    C = [setup(side) for side in ('right', 'left')]
    for q in C:
        m = D.pose()
        for i in q.items:
            move(q.parts[i.name], m[i.group])
        print('home', [(a, b) for a, b in itertools.combinations(q.parts, 2) if touch(q.parts[a], q.parts[b])], flush=True)
    t0 = time.time()
    with (OUT / 'positions.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for name, Q in [('grid', None), *samples()]:
            cases[name] = {}
            world = []
            cache = []
            for s, c in zip((-1, 1), C):
                if Q is None:
                    if s == 1:
                        continue
                    p, r = grid()
                else:
                    if limit is not None:
                        Q = Q[:limit]
                    t, R, k, p, r = leg(Q, s)
                m = matrices(p, r)
                a = properties(p, r)
                hits = []
                if Q is not None:
                    T = np.tile(np.eye(4), (len(p), 1, 1))
                    T[:, :3, :3] = R
                    T[:, :3, 3] = t
                    world.append({key: T @ x for key, x in m.items()})
                    thigh = rotate('y', -k)
                for i in range(len(p)):
                    h = c.internal(m, i, True)
                    if Q is not None:
                        move(c.thigh, D.tf(thigh[i], [0, 0, 60] + thigh[i] @ [0, 0, 40.5]))
                        if touch(c.lower, c.thigh):
                            h.append('fixed/thigh')
                        for key, o in c.merged.items():
                            if key != 'calf' and touch(o, c.thigh):
                                h.append(key + '/thigh')
                    hits.append('|'.join(h))
                stats = dict(n=len(a), minimum=a.min(0).tolist(), maximum=a.max(0).tolist(),
                             collisions=dict(Counter(v for v in hits if v)))
                cases[name][str(s)] = stats
                print(name, s, len(p), stats['collisions'], f'{time.time()-t0:.1f}s', flush=True)
                cache.append((s, a, hits))
            inter = [''] * len(p)
            if Q is not None:
                for i in range(len(p)):
                    for c, m in zip(C, world):
                        c.set(m, i)
                    inter[i] = '|'.join(x + '/' + y for x, u in C[0].merged.items()
                                        for y, v in C[1].merged.items() if touch(u, v))
                cases[name]['between'] = dict(Counter(x for x in inter if x))
                print('both', cases[name]['between'], f'{time.time()-t0:.1f}s', flush=True)
            for s, a, hits in cache:
                for i, row in enumerate(a):
                    w.writerow([name, i, s, *[format(x, '.8g') for x in row], hits[i], inter[i]])
            if limit is not None:
                break
    (OUT / 'summary.json').write_text(json.dumps(cases, indent=2), encoding='utf-8')
    print('done', f'{time.time()-t0:.1f}s')


if __name__ == '__main__':
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else None
    run(lim)
