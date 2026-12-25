"""评估防转杆与球窝座（阶梯圆柱）的最小间隙，扫描 a,b 与 boss 半径/高度。"""
import numpy as np


def clearance(a, b, rb, hb, rm, hm, rn):
    L = np.hypot(a, b)
    worst = 1e9
    wp = None
    for pd in np.arange(-50, 50.1, 1.0):
        p = np.radians(pd)
        A = np.array([a * np.cos(p), 0, -a * np.sin(p)])
        C = np.array([0, b, 0])
        w = (C - A) / L
        for s in np.linspace(1.8, L - 1.8, 400):
            P = A + s * w
            r = np.hypot(P[0], P[1])
            z = P[2]
            if z < 0:
                R = 0
            elif z <= hb:
                R = rb
            elif z <= hm:
                R = rm
            elif z <= 9.6:
                R = rn
            else:
                R = 0
            c = r - R - 1.0
            if c < worst:
                worst = c
                wp = (float(pd), round(float(s), 2), P.round(2).tolist())
    return round(worst, 3), wp


if __name__ == '__main__':
    for b in [17, 19, 20, 21, 22, 24]:
        for rb in [6.5, 6.0]:
            print('b', b, 'rb', rb, clearance(9, b, rb, 3.0, 5.2, 4.5, 3.0))
