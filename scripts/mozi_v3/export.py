"""导出 V3 机械方案。零件本地坐标为毫米，装配 GLB 以米为单位。"""
import csv,json
from dataclasses import asdict
from design import *
from states import ROOT


def cad(scene,filename):
    clone=scene.copy()
    clone.apply_transform(tf(rotate('x',-np.pi/2)))
    clone=clone.scaled(.001)
    clone.export(OUT/filename)
    assert np.allclose(tm.load_scene(OUT/filename).bounds,clone.bounds,atol=1.e-6)


def views():
    full=tm.Scene()
    old=tm.Scene()
    for name,m in original():
        if any(x in name for x in ('knee','ankle','foot')):
            if 'right' in name:
                old.add_geometry(m.copy().apply_translation([-23.68,48.5,-27.5]),node_name=name)
        else:full.add_geometry(m,node_name=name,geom_name=name)
    for side,sign in [('left',1),('right',-1)]:
        parts=pieces(side)
        scene=assembly(parts)
        for name,solid in scene.geometry.items():
            mat=scene.graph[name][0]
            full.add_geometry(solid.copy(),node_name=side+'_'+name,geom_name=side+'_'+name,
                              transform=tf(t=[23.68,sign*48.5,27.5])@mat)
    return full,old,scene,parts


def original():
    src=tm.load_scene(V2/'MOZI-V2/MOZI-V2.glb')
    for name in src.graph.nodes_geometry:
        mat,key=src.graph[name]
        g=src.geometry[key].copy().apply_transform(mat)
        g.apply_transform(tf(rotate('x',np.pi/2))).apply_scale(1000)
        yield name,g


def main():
    path=OUT/'STL-mm'
    path.mkdir(parents=True,exist_ok=True)
    full,old,scene,parts=views()
    cad(full,'MOZI-V3.glb')
    cad(scene,'V3-ankle.glb')
    cad(assembly(parts,hide=['cowl']),'V3-open.glb')
    cad(assembly(parts,np.radians(-20),np.radians(12)),'V3-pitch-20-roll12.glb')
    with (OUT/'BOM.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow('单腿零件名 运动组 类型 长X毫米 宽Y毫米 高Z毫米 假设密度克每立方厘米 估算克'.split())
        for i in parts:
            g=i.solid
            w.writerow([i.name,i.group,'设计件' if i.make else '占位或原件',*np.round(g.extents,3),
                        i.density or '按件',round(g.volume*i.density/1000,3) if i.density else 21])
            if i.make and i.name!='arm_minus':
                name={'carrier':'carrier_right','arm_plus':'arm'}.get(i.name,i.name)
                g.export(path/(name+'.stl'))
    pieces('left')[0].solid.export(path/'carrier_left.stl')
    for file in path.glob('*.stl'):
        m=tm.load_mesh(file)
        assert m.is_volume and m.body_count==1,file.name
    print('mass foot',sum(i.solid.volume*i.density/1000 for i in parts if i.group=='foot'))
    print('mass unit',42+sum(i.solid.volume*i.density/1000 for i in parts))
    print('old',old.bounds,'new',scene.bounds)
    print('full',full.bounds)
    params=dict(link=asdict(K),length=K.length,zero={k:m.tolist() for k,m in pose().items()})
    (OUT/'assembly-mm.json').write_text(json.dumps(params,indent=2),encoding='utf-8')


if __name__=='__main__':main()
