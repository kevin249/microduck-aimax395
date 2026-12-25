"""检查 S2 转身动作跨腿干涉的零件与穿透深度。"""
import numpy as np
import fcl
import s2_audit as A
from states import samples

C = [A.Check('right'), A.Check('left')]
for name, Q in samples():
    if name not in ('action_v2_turn_L_91001', 'action_v2_turn_R_91001'):
        continue
    tL, RL, kL, pL, rL = A.leg(Q, -1)
    tR, RR, kR, pR, rR = A.leg(Q, 1)
    mL = A.matrices(pL, rL)
    mR = A.matrices(pR, rR)
    TL = np.tile(np.eye(4), (len(pL), 1, 1)); TL[:, :3, :3] = RL; TL[:, :3, 3] = tL
    TR = np.tile(np.eye(4), (len(pR), 1, 1)); TR[:, :3, :3] = RR; TR[:, :3, 3] = tR
    wL = {k: TL @ x for k, x in mL.items()}
    wR = {k: TR @ x for k, x in mR.items()}
    for i in range(len(pL)):
        hits = []
        for ka, u in C[0].merged.items():
            for kb, v in C[1].merged.items():
                A.move(u, wL[ka][i]); A.move(v, wR[kb][i])
                req = fcl.CollisionRequest(num_max_contacts=1)
                res = fcl.CollisionResult()
                if fcl.collide(u, v, req, res) > 0:
                    depth = max(c.penetration_depth for c in res.contacts)
                    hits.append((ka, kb, round(float(depth), 2)))
        if hits:
            print(name, 'frame', i, 'pL,rL=%.1f,%.1f' % (np.degrees(pL[i]), np.degrees(rL[i])), hits)
