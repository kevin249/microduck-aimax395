"""把装配实体嵌入离线 HTML，不需要外部模型服务。"""
import base64,json
from pathlib import Path
from dataclasses import asdict
from design import *


def data():
    records=[]
    for i in pieces():
        g=i.solid
        verts=g.triangles.reshape(-1,3)
        a=np.hstack([verts,np.repeat(g.face_normals,3,axis=0)])
        b=base64.b64encode(a.astype('<f4').tobytes()).decode('ascii')
        records.append([i.name,i.group,PALETTE[i.color],b])
    return json.dumps(dict(parts=records,link=asdict(K),length=K.length))


if __name__=='__main__':
    html=Path(__file__).with_name('view.html').read_text(encoding='utf-8')
    (OUT/'V3.html').write_text(html.replace('/*DATA*/null',data()),encoding='utf-8')
