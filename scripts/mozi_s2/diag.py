"""定位 S2 十字轴干涉：打印若干姿态下 carrier 与 deck / cup_x 的接触点。"""
import numpy as np
import fcl
import s2_audit as A
import s2_design as D

items = {x.name: x for x in D.pieces('right')}
req = fcl.CollisionRequest(num_max_contacts=8)


def collide(na, nb, mats, i=0):
    a = A.bvh(items[na].solid)
    b = A.bvh(items[nb].solid)
    A.move(a, mats[items[na].group][i])
    A.move(b, mats[items[nb].group][i])
    res = fcl.CollisionResult()
    n = fcl.collide(a, b, req, res)
    pts = np.array([c.pos for c in res.contacts]) if n else np.zeros((0, 3))
    return n, pts.round(2)


for p, r in [(0, 0), (-50, 0), (-30, 0), (-10, 0), (10, 0), (30, 0), (50, 0), (0, 20), (0, -20), (-30, 20)]:
    mats = A.matrices(np.array([np.radians(p)]), np.array([np.radians(r)]))
    for na, nb in [('carrier', 'deck'), ('carrier', 'cup_x_plus'), ('carrier', 'cup_y_plus')]:
        n, pts = collide(na, nb, mats)
        if n:
            print(f'p={p:+d} r={r:+d} {na}/{nb}: n={n} pts={pts.tolist()}')
