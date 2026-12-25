"""MOZI V3，静态装配样件。零件局部单位为 mm，原点在踝轴交点。"""
from dataclasses import dataclass
import numpy as np
import trimesh as tm
import manifold3d as md
from states import SRC, OUT, V2, rotate
from linkage import Link

M=md.Manifold
K=Link()
PALETTE=dict(orange='#fa7529',dark='#24313c',graphite='#414e60',metal='#c1ccd3',
             brass='#db9c40',aqua='#2eb3b5',rubber='#131f2a',blue='#5987a5')


def box(c,d):
    return M.cube(d,center=True).translate(c)


def cylinder(c,r,length,axis=2):
    return M.cylinder(length,r,center=True,quality=32).rotate([(axis==1)*90,(axis==0)*90,0]).translate(c)


def roundplate(c,d,r):
    x,y,z=d
    return md.CrossSection.square([x-2*r,y-2*r],center=True).offset(
        r,quality=40).extrude(z).translate([c[0],c[1],c[2]-z/2])


def mesh(solid):
    assert solid.status()==md.Error.NoError
    g=solid.to_mesh()
    t=tm.Trimesh(g.vert_properties[:,:3],g.tri_verts)
    assert t.is_volume
    return t


def frame(side):
    # 直接保留原小腿的上端接口，膝轴至踝轴仍为 60。
    m=tm.load_mesh(SRC/(side+'_knee.STL'))
    m.apply_scale(1000).apply_translation([0,14.5 if side=='left' else -14.5,60])
    part=M(md.Mesh(m.vertices.astype('f'),m.faces.astype('uint32'))).trim_by_plane([0,0,1],50.2)
    # 两道外侧梁，窗口给线束与固定带留空间。
    for s in (-1,1):
        part+=box([3,19.45*s,49.1],[15,7.1,6.4])
        part+=box([6,22.1*s,29.6],[22,1.8,39.2])-box([6,s*22.1,30],[14,6,25])
        part+=box([8,19.4*s,46.65],[15,6,1.7])
        # 两侧后挡边，避开直径 16.3 的输出盘。保留前方插入通道。
        part+=box([-6.1,22.1*s,33.4],[3.2,1.8,22])
        part+=box([-7.1,21.15*s,33.4],[1.5,3.4,22])
    base=roundplate([7.8,0,10.15],[15.4,46,1.6],3)
    base+=box([0,0,10.45],[8,18.4,1.0])
    base-=box([0,0,8.85],[11,12.2,2.5])
    for s in (-1,1):
        base-=box([7,s*15,11],[8,8,6])
        base+=box([0,s*7.6,5.45],[8,3,10.9])+cylinder([0,s*7.6,0],4,3,1)
    part+=base
    part-=cylinder([0,0,0],1.65,26,1)
    # 薄的中央隔板限制左右壳体横向窜动，前后各有挡边。
    part+=box([7,0,27.5],[9,.9,34.8])
    for s in (-1,1):
        part+=box([5,s*22.05,10.4],[16,1.9,1.8])
    for z in (18,42):
        part-=cylinder([14,0,z],1.05,55,1)-box([14,0,z],[4,42,4])
    return part


def guard():
    # U 形护面从前侧装入，不覆盖输出端。留三道散热槽。
    outer=roundplate([11.7,0,30],[22,49.2,32],5)
    outer-=roundplate([10.1,0,30],[22.4,46.4,36],4)
    outer-=box([0,0,30],[12,44,36])
    for z in [24,30,36]:
        cut=box([22,0,z],[5,23,2.4])
        for s in [-1,1]:
            cut+=cylinder([22,11.5*s,z],1.2,5,0)
        outer-=cut
    for s in (-1,1):
        outer-=box([11,24*s,30],[10,4,17])
        # 前盖内侧压条抵近端盖外侧平面，预留薄垫。
        outer+=box([20.7,16.2*s,21.55],[1.6,3.4,10.5])
    for z in (18,42):
        outer-=cylinder([14,0,z],1.15,55,1)
    return outer


def shoe():
    # 平底为原 95.35 × 44 包络，四角和边沿单独过渡。前掌挖孔以减重。
    deck=roundplate([4.175,0,-24],[95.35,44,3],10)
    for x,w in [(-33,12),(26,14),(42,9)]:
        for s in [-1,1]:
            deck-=roundplate([x,s*10.5,-24],[w,14,7],2)
    for s in (-1,1):
        deck+=box([7.6*s,0,-11.3],[2.6,8,22.8])+cylinder([7.6*s,0,0],4,2.6,0)
        # 下球座，球销轴沿足部 X 方向，后侧留出球窝转动空间。
        center=K.lower(0.,0.,s)+5.15*K.pin(s)
        head=cylinder([0,0,0],2.85,2.6,1).rotate([-s*K.pin_deg,0,0]).translate(center)
        boss=(head+box([-K.rear,19.3*s,-22.45],[6,3.8,.6])).hull()
        boss-=cylinder([0,0,0],1.15,10,1).rotate([-s*K.pin_deg,0,0]).translate(center)
        deck+=boss
        deck+=box([0,s*3.4,-21.6],[21,2,2.2])
    return deck-cylinder([0,0,0],1.65,26,0)


def arm():
    # 沿 +Y 制作右手系曲柄，绕 X 正负旋转适配镜像。
    piece=cylinder([0,0,0],5,2.6,0)+box([0,K.radius/2,0],[2.6,K.radius,5])
    piece+=cylinder([0,K.radius,0],3,2.6,0)
    piece-=cylinder([0,K.radius,0],1.1,5,0)
    return piece-cylinder([0,0,0],2.5,5,0)


def servo(sign):
    # 由原装配网格移除两个支架和前轴，保留驱动本体、端盖和输出盘。
    g=tm.load_mesh(SRC/'right_ankle_pitch.STL').apply_scale(1000)
    parts=sorted(g.split(only_watertight=False,repair=False),key=lambda m:-abs(m.volume))
    assert len(parts)==20 and abs(parts[3].volume-1228)<1
    m=tm.util.concatenate([m for i,m in enumerate(parts) if i not in (0,1,3)])
    x,y,z=m.vertices.T.copy()
    m.vertices=np.column_stack([y-9.,x+sign*K.y,K.z-z])
    return m


@dataclass
class Part:
    name:str
    solid:tm.Trimesh
    color:str
    group:str
    density:float
    make:bool


def pieces(side='right'):
    items=[]
    def add(n,s,c,g='calf',density=1.24,make=True):
        m=s if isinstance(s,tm.Trimesh) else mesh(s)
        if make:
            assert m.body_count==1,(n,m.body_count)
        items.append(Part(n,m,c,g,density,make))

    add('carrier',frame(side),'graphite')
    add('cowl',guard(),'orange')
    add('deck',shoe(),'orange','foot')
    add('tread',roundplate([4.175,0,-26.5],[95.35,44,2],10),'rubber','foot',1.2)
    # 一体十字芯轴，销径 3，叉耳孔径 3.3；销轴装配顺序待分解。
    cross=box([0,0,0],[8,8,8])+cylinder([0,0,0],1.5,19.8,1)+cylinder([0,0,0],1.5,20.4,0)
    add('cross',cross,'metal','cross',2.7)
    for s,key in [(1,'plus'),(-1,'minus')]:
        add('servo_'+key,servo(s),'dark','calf',0,False)
        add('coupler_'+key,cylinder([-11.25,s*K.y,K.z],2.46,4.5,0),'brass','calf',2.7,False)
        add('arm_'+key,arm(),'aqua','arm_'+key,2.7)
        add('top_pin_'+key,cylinder([(K.x+12.)/2,K.radius,0],1,-12-K.x+2,0),'metal','arm_'+key,7.8,False)
        pin=cylinder([0,0,0],1,7.9,1).rotate([-s*K.pin_deg,0,0])
        add('base_pin_'+key,pin.translate(K.lower(0.,0.,s)+2.95*K.pin(s)),'metal','foot',7.8,False)
        L=K.length
        add('rod_'+key,cylinder([0,0,L/2],1.15,L-5.),'metal','rod_'+key,2.7,False)
        for j,z in enumerate((0,L)):
            add(f'end{j}_'+key,M.sphere(2.65,24).translate([0,0,z]),'brass','rod_'+key,3.,False)
    return items


def tf(R=np.eye(3),t=(0,0,0)):
    mat=np.eye(4)
    mat[:3,:3]=R
    mat[:3,3]=t
    return mat


def pose(p=0.,r=0.):
    Rp=rotate('y',p)
    result=dict(calf=np.eye(4),cross=tf(Rp),foot=tf(Rp@rotate('x',r)))
    for s,key in [(1,'plus'),(-1,'minus')]:
        a=K.solve(p,r,s)
        top=K.upper(a,s)
        lower=K.lower(p,r,s)
        rot=rotate('x',a if s==1 else np.pi-a)
        result['arm_'+key]=tf(rot,[-12,s*K.y,K.z])
        result['rod_'+key]=tm.geometry.align_vectors([0,0,1],top-lower)
        result['rod_'+key][:3,3]=lower
    return result


def assembly(items,p=0.,r=0.,hide=()):
    scene=tm.Scene()
    mats=pose(p,r)
    for item in items:
        if item.name in hide:
            continue
        solid=item.solid.copy()
        solid.visual.face_colors=tm.visual.color.hex_to_rgba(PALETTE[item.color])
        scene.add_geometry(solid,geom_name=item.name,node_name=item.name,transform=mats[item.group])
    return scene


if __name__=='__main__':
    from pathlib import Path
    print('rod',K.length)
    for i in pieces():
        print(i.name,i.solid.bounds.round(2).tolist(),round(i.solid.volume*i.density/1000,3))
