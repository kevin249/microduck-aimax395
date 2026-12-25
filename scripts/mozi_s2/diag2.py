"""用顶点最近距离定位 S2 carrier/deck 干涉位置（世界坐标）。"""
import numpy as np
from scipy.spatial import cKDTree
import s2_audit as A
import s2_design as D

items = {x.name: x for x in D.pieces('right')}
car = items['carrier'].solid
deck = items['deck'].solid

for p, r in [(-50, 0), (-30, 0), (0, 0), (30, 0), (50, 0), (-30, 20)]:
    mats = A.matrices(np.array([np.radians(p)]), np.array([np.radians(r)]))
    T = mats['foot'][0]
    dv = deck.vertices @ T[:3, :3].T + T[:3, 3]
    tree = cKDTree(car.vertices)
    d, i = tree.query(dv)
    j = int(np.argmin(d))
    print(f'p={p:+d} r={r:+d} min_d={d[j]:.2f} deck_pt={dv[j].round(2)} car_pt={car.vertices[i[j]].round(2)}')
