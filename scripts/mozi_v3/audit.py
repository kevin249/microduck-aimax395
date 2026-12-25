"""静态 CAD 数据审查，读取 V2 存档。无物理求解、策略推理或训练。"""
from collections import Counter
import itertools, csv, json, io, tarfile
import fcl
import numpy as np
from states import samples,rotate,leg,V2,OUT,SRC
from design import K,tm,pieces,tf,pose
from linkage import grid


def bvh(m):
    a=fcl.BVHModel()
    a.beginModel(len(m.vertices),len(m.faces))
    a.addSubModel(np.asarray(m.vertices),np.asarray(m.faces,dtype=np.int32))
    a.endModel()
    return fcl.CollisionObject(a)


def move(ob,mat):
    ob.setTransform(fcl.Transform(np.ascontiguousarray(mat[:3,:3]),np.ascontiguousarray(mat[:3,3])))


def touch(a,b):
    return fcl.collide(a,b,fcl.CollisionRequest(num_max_contacts=1),fcl.CollisionResult())>0


def matrices(p,r):
    n=len(p)
    def mat(R,x=None):
        t=np.tile(np.eye(4),(n,1,1))
        t[:,:3,:3]=R
        if x is not None:t[:,:3,3]=x
        return t
    rp=rotate('y',p)
    out={'calf':mat(np.eye(3)),'cross':mat(rp),'foot':mat(rp@rotate('x',r))}
    for sign,side in [(1,'plus'),(-1,'minus')]:
        a=K.solve(p,r,sign)
        u=K.upper(a,sign)
        b=K.lower(p,r,sign)
        out['arm_'+side]=mat(rotate('x',a if sign==1 else np.pi-a),[-12,sign*K.y,K.z])
        w=(u-b)/K.length
        x=np.stack([w[:,2],np.zeros(n),-w[:,0]],1)
        x/=np.linalg.norm(x,axis=1)[:,None]
        out['rod_'+side]=mat(np.stack([x,np.cross(w,x),w],axis=-1),b)
    return out


class Check:
    def __init__(self,side):
        self.items=pieces(side)
        self.parts={i.name:bvh(i.solid) for i in self.items}
        self.merged={}
        self.split={}
        for i in self.items:
            self.split.setdefault(i.group,[]).append(i)
        for k,items in self.split.items():
            self.merged[k]=bvh(tm.util.concatenate([i.solid for i in items]))
        self.pairs=[(a,b) for a,b in itertools.combinations(self.merged,2)
                    if not (b.startswith('rod') and (a=='foot' or a=='arm'+b[3:]))]
        self.extra=[]
        for s in ('plus','minus'):
            self.extra.extend([('rod_'+s,'base_pin_'+s),('rod_'+s,'top_pin_'+s)])
            for j in ['rod_'+s,'end0_'+s,'end1_'+s]:
                self.extra.extend([(j,'deck'),(j,'arm_'+s)])
        self.byname={i.name:i.group for i in self.items}
        self.thigh=bvh(tm.load_mesh(SRC/(side+'_hip_yaw.STL')).apply_scale(1000))

    def set(self,mats,i):
        for k,o in self.merged.items():
            move(o,mats[k][i])

    def internal(self,mats,i,verbose=False):
        self.set(mats,i)
        hits=[]
        for a,b in self.pairs:
            if touch(self.merged[a],self.merged[b]):
                if verbose:
                    for u,v in itertools.product(self.split[a],self.split[b]):
                        move(self.parts[u.name],mats[a][i])
                        move(self.parts[v.name],mats[b][i])
                        if touch(self.parts[u.name],self.parts[v.name]):
                            hits.append(u.name+'/'+v.name)
                else:hits.append(a+'/'+b)
        for k in {n for pair in self.extra for n in pair}:
            move(self.parts[k],mats[self.byname[k]][i])
        for a,b in self.extra:
            if touch(self.parts[a],self.parts[b]):hits.append(a+'/'+b)
        return hits


def probe():
    q=Check('right')
    mats=pose()
    for i in q.items:move(q.parts[i.name],mats[i.group])
    print('home',[(a,b) for a,b in itertools.combinations(q.parts,2) if touch(q.parts[a],q.parts[b])])
    for p,r in [grid()]+[(v[::8,15],v[::8,16]) for n,v in samples()]:
        m=matrices(p,r); hits=Counter()
        for i in range(len(p)):
            hits.update(q.internal(m,i,True))
        print(len(p),hits,flush=True)


if __name__=='__main__':probe()
