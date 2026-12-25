"""直接投影装配网格，按深度缓冲生成正交 CAD 视图。"""
from export import *
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import maximum_filter,minimum_filter


def viewport(scene,width,height,az,el,scale,target):
    # 正交投影，Y 向左，启动深度测试
    a,e=np.radians([az,el])
    basis=np.array([[-np.sin(a),np.cos(a),0],[-np.cos(a)*np.sin(e),-np.sin(a)*np.sin(e),np.cos(e)],
                    [np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)]])
    zbuf=np.full(height*width,-1.e6,np.float64)
    img=np.full((height*width,3),[240,242,242],np.uint8)
    for node in scene.graph.nodes_geometry:
        mat,key=scene.graph[node]
        obj=scene.geometry[key]
        normals=obj.face_normals@mat[:3,:3].T@basis.T
        use=normals[:,2]>1.e-6
        N=normals[use]
        xyz=(tm.transform_points(obj.vertices,mat)-target)@basis.T
        xyz=xyz*[scale,-scale,1]+[width/2,height/2,0]
        tri=xyz[obj.faces[use]]
        light=.60+.41*np.clip(N@[-.45,.76,.46],0,1)+.10*np.clip(N@[.8,.22,.55],0,1)
        shine=35*np.clip(N@[-.24,.48,.84],0,1)**22+12*(1-N[:,2])**3
        rgb=np.clip(obj.visual.face_colors[use,:3]*light[:,None]+shine[:,None],0,255).astype('uint8')
        lo=np.maximum(np.ceil(tri[:,:,:2].min(1)).astype(int),0)
        hi=np.minimum(np.floor(tri[:,:,:2].max(1)).astype(int),[width-1,height-1])
        dim=np.maximum(hi-lo+1,0)
        cnt=dim[:,0]*dim[:,1]
        sums=np.cumsum(cnt)
        start=0
        while start<len(cnt):
            end=min(len(cnt),int(np.searchsorted(sums,sums[start]+280000))+1)
            ids=np.repeat(np.arange(start,end),cnt[start:end])
            start=end
            if not len(ids):continue
            t=np.arange(len(ids))-(sums[ids]-cnt[ids])+(sums[ids[0]]-cnt[ids[0]])
            xx=lo[ids,0]+t%dim[ids,0]
            yy=lo[ids,1]+t//dim[ids,0]
            A,B,C=tri[ids].transpose(1,2,0)
            dx,dy=xx-A[0],yy-A[1]
            b=B-A
            c=C-A
            det=b[0]*c[1]-b[1]*c[0]
            u=(dx*c[1]-dy*c[0])/det
            v=(dy*b[0]-dx*b[1])/det
            hit=(u>=-1e-8)&(v>=-1e-8)&(u+v<=1.00000001)
            idx=(xx+width*yy)[hit]
            z=(A[2]+u*b[2]+v*c[2])[hit]
            np.maximum.at(zbuf,idx,z)
            front=z>=zbuf[idx]
            img[idx[front]]=rgb[ids[hit][front]]
    z=zbuf.reshape(height,width)
    shade=(maximum_filter(z,size=4)-z>2.5)&(z>-1.e5)
    im=img.reshape(height,width,3)
    im[shade]=(im[shade]*.69).astype('uint8')
    return Image.fromarray(im)


def poster():
    full,old,scene,items=views()
    opened=assembly(items,hide=['cowl'])
    def font(size,bold=False):
        return ImageFont.truetype('C:/Windows/Fonts/msyh'+('bd' if bold else '')+'.ttc',size)
    def card(x,y,w,h,model,az,el,sc,ctr,title,subtitle):
        img=viewport(model,w*2,(h-90)*2,az,el,sc*2,ctr)
        board.paste(img.resize((w,h-90),Image.Resampling.LANCZOS),(x,y))
        d.text((x+8,y+h-77),title,fill='#162b3b',font=font(24,True))
        d.text((x+8,y+h-39),subtitle,fill='#506473',font=font(18))
    board=Image.new('RGB',(1680,1010),'white')
    d=ImageDraw.Draw(board)
    d.text((44,26),'MOZI   /   V3',font=font(38,True),fill='#d85a13')
    d.text((330,26),'双舵机上移  ·  并联推杆踝',font=font(36,True),fill='#152e40')
    d.text((1376,43),'静态 CAD    /    结构样机',font=font(22),fill='#586b78')
    card(44,116,510,862,full,32,9,2.08,[24,0,163],'01   整机装配','保留原膝轴与踝轴间距 60 mm')
    card(570,116,525,424,old,90,0,3.0,[4,0,20],'02   V2 侧面','原后跟外廓距踝轴 47 mm')
    card(1111,116,525,424,scene,90,0,3.0,[4,0,20],'03   V3 侧面  ·  同比例','后跟外廓 43.5 mm，底板与鞋底合计 5 mm')
    card(570,555,525,423,opened,34,17,2.55,[4,0,16],'04   拆下前护罩','两台舵机竖置并排，输出轴朝后')
    card(1111,555,525,423,scene,202,14,2.55,[4,0,18],'05   后侧传动','青色摇臂推动两根银色连杆，金色为球头')
    board.save(OUT/'V3.png')
    board.resize((1120,673),Image.Resampling.LANCZOS).save(OUT/'preview.png')


if __name__=='__main__':poster()
