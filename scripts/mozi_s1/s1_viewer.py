"""把 S1 装配实体嵌入离线 HTML，不需要外部模型服务。"""
import sys
from pathlib import Path
V3DIR = Path(__file__).resolve().parents[1] / 'mozi_v3'
if str(V3DIR) not in sys.path:
    sys.path.insert(0, str(V3DIR))
import base64, json
from dataclasses import asdict
import numpy as np
import s1_design as D


def data():
    records = []
    for i in D.pieces():
        g = i.solid
        verts = g.triangles.reshape(-1, 3)
        a = np.hstack([verts, np.repeat(g.face_normals, 3, axis=0)])
        b = base64.b64encode(a.astype('<f4').tobytes()).decode('ascii')
        records.append([i.name, i.group, D.PALETTE[i.color], b])
    return json.dumps(dict(parts=records, link=asdict(D.K), length=D.K.length,
                           anti=dict(a=D.ANTI_A, b=D.ANTI_B, length=D.ANTI_L)))


if __name__ == '__main__':
    html = Path(__file__).with_name('view_s1.html').read_text(encoding='utf-8')
    (D.OUT / 'S1.html').write_text(html.replace('/*DATA*/null', data()), encoding='utf-8')
    print('written', D.OUT / 'S1.html')
