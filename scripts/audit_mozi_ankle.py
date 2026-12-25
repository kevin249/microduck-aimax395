"""将已有实际姿态中的俯仰与侧摆成对代入静态三角面装配，逐帧核查脚板与小腿。"""
from check_mozi_ankle import read, bvh, fcl, Rotation, np, REPORT, csv
from collections import defaultdict


def audit():
    counters=defaultdict(lambda:[0,0,0,0])
    shapes={}
    for s in ("left","right"):
        shapes[s]=bvh(read(s+"_knee")),bvh(read(s+"_ankle_roll"))
    request=fcl.CollisionRequest(num_max_contacts=1)
    with (REPORT/"ankle-records.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            s=row["side"]
            delta={"v2":0,"v2-r1":1,"v2-r2":2}[row["variant"]]
            key=row["trace"],s
            knee,foot=shapes[s]
            p,r=float(row["pitch"]),float(row["roll"])
            R=Rotation.from_rotvec([0,-p,0]).as_matrix()
            knee.setTransform(fcl.Transform(R,R@np.array([0.,0.,60.])))
            rm=Rotation.from_rotvec([r,0,0]).as_matrix()
            def hit(d):
                xyz=[d-18.5,14.5,.075] if s=="right" else [d-18.5,-14.5,0.]
                foot.setTransform(fcl.Transform(rm,np.array(xyz)))
                return bool(fcl.collide(foot,knee,request,fcl.CollisionResult()))
            c=counters[key]
            current=hit(delta)
            before=current if delta==0 else hit(0)
            c[0]+=1
            c[1]+=current
            c[2]+=before
            c[3]+=current and not before
    with (REPORT/"ankle-trace-audit.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["原始记录","侧别","姿态数","当前相交","同姿态原支架相交","新出现相交"])
        for k,c in counters.items():
            writer.writerow([*k,*c])
            if c[1] or c[2]:print(k,c)
    print("total",np.sum(list(counters.values()),axis=0))


if __name__=="__main__":
    audit()
