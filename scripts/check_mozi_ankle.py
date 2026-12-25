"""三角面核查俯仰支架、侧摆关节和小腿。对照原始装配的接触与新增相交。"""
import csv
import numpy as np
import fcl
import trimesh as tm
from scipy.spatial.transform import Rotation
from check_mozi_v2_cad import bvh, MODEL, ASSETS, REPORT


def read(name):
    return tm.load_mesh(MODEL / "meshes"/(name+".STL")).apply_scale(1000)


def check():
    rows = []
    for side, sign in (("right",1),("left",-1)):
        knee = bvh(read(side+"_knee"))
        guard = bvh(tm.load_mesh(ASSETS / (side+"_knee_panel.stl")))
        foot = bvh(read(side+"_ankle_roll"))
        stock = read(side+"_ankle_pitch")
        components = sorted(stock.split(only_watertight=False,repair=False),key=lambda m:-abs(m.volume))
        motor = bvh(tm.util.concatenate([m for i,m in enumerate(components) if i not in (0,1,3)]))
        request = fcl.CollisionRequest(num_max_contacts=1)
        def overlaps(a,b):
            return bool(fcl.collide(a,b,request,fcl.CollisionResult()))
        for delta in range(3):
            folder = ASSETS / f"r{delta}"
            rear,front = [bvh(tm.load_mesh(folder / f"{side}_{n}.stl") if delta else components[i])
                          for i,n in enumerate(("rear","front"))]
            shaft = bvh(components[3].copy().apply_translation([delta,0,0]))
            def record(pair, pitch, roll, a, b):
                rows.append((side,delta,pair,round(pitch,6),round(roll,6),int(overlaps(a,b))))
            record("rear_motor",0,0,rear,motor)
            record("front_motor",0,0,front,motor)
            record("shaft_motor",0,0,shaft,motor)
            pos = [-18.5+delta,14.5*sign,.075 if sign==1 else 0.]
            for r in np.linspace(-.524,.524,31):
                foot.setTransform(fcl.Transform(Rotation.from_rotvec([r,0,0]).as_matrix(),np.array(pos)))
                for n,o in (("motor",motor),("front",front),("rear",rear),("shaft",shaft)):
                    record("foot_"+n,0,r,foot,o)
            for p in np.linspace(-.873,.873,51):
                R = Rotation.from_rotvec([0,-p,0]).as_matrix()
                for part in (knee,guard):
                    part.setTransform(fcl.Transform(R,R @ np.array([0.,0.,60.])))
                for n,o in (("front",front),("rear",rear),("shaft",shaft)):
                    record("knee_"+n,p,0,knee,o)
                    record("guard_"+n,p,0,guard,o)
                for r in np.linspace(-.524,.524,31):
                    foot.setTransform(fcl.Transform(Rotation.from_rotvec([r,0,0]).as_matrix(),np.array(pos)))
                    record("foot_knee",p,r,foot,knee)
                    record("foot_guard",p,r,foot,guard)
    with (REPORT/"ankle-sweep.csv").open("w",newline="",encoding="utf-8-sig") as handle:
        w=csv.writer(handle)
        w.writerow(["侧别","后移毫米","检查对","俯仰弧度","侧摆弧度","表面相交"])
        w.writerows(rows)
    baseline = {(s,n,p,r) for s,d,n,p,r,hit in rows if d==0 and hit}
    from collections import Counter
    for delta in range(3):
        hits = [(s,n,p,r) for s,d,n,p,r,hit in rows if d==delta and hit]
        print(delta,len(hits),Counter(n for s,n,p,r in hits), "new", Counter(n for s,n,p,r in hits if (s,n,p,r) not in baseline))


if __name__=="__main__":
    check()
