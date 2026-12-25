"""MOZI V3 并联踝静态几何。X 前、Y 左、Z 上。长度毫米，角度弧度。"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Link:
    # 电机曲柄回转面坐标、曲柄半径、下球头坐标的绝对值以及中位角。
    x: float = -21.
    y: float = 10.8
    z: float = 35.85
    radius: float = 20.
    rear: float = 16.
    span: float = 15.
    height: float = -8.
    zero_deg: float = -6.
    pin_deg: float = 20.5

    def pin(self,side):
        a=np.radians(self.pin_deg)
        return np.array([0.,side*np.cos(a),-np.sin(a)])

    @property
    def zero(self):
        return np.radians(self.zero_deg)

    @property
    def length(self):
        return float(np.linalg.norm(self.upper(self.zero, 1)-self.lower(0., 0., 1)))

    def upper(self, t, side):
        return np.stack([self.x+np.zeros_like(t), side*(self.y+self.radius*np.cos(t)),
                         self.z+self.radius*np.sin(t)], axis=-1)

    def lower(self,p,r,side):
        x,y,z=-self.rear,side*self.span,self.height
        v=y*np.sin(r)+z*np.cos(r)
        return np.stack([x*np.cos(p)+v*np.sin(p),y*np.cos(r)-z*np.sin(r),
                         -x*np.sin(p)+v*np.cos(p)],axis=-1)

    def solve(self,p,r,side):
        b=self.lower(p,r,side)
        dx,dy,dz=np.moveaxis(b-[self.x,side*self.y,self.z],-1,0)
        c=(dx*dx+dy*dy+dz*dz+self.radius**2-self.length**2)/(2*self.radius)
        norm=np.hypot(dy,dz)
        ratio=c/np.maximum(norm,1.e-12)
        t=np.arctan2(side*dy,-dz)-np.arcsin(np.clip(ratio,-1.,1.))
        return np.where((np.abs(ratio)<1)&(norm>1.e-12), t, np.nan)

    def inverse(self,p,r):
        return np.stack([self.solve(p,r,s) for s in (1,-1)],axis=-1)

    def jacobian(self,p,r):
        h=1e-6
        return np.stack([self.inverse(p+h,r)-self.inverse(p-h,r),
                         self.inverse(p,r+h)-self.inverse(p,r-h)],axis=-1)/(2*h)


def records(folder):
    data=np.genfromtxt(Path(folder)/'ankle-records.csv',delimiter=',',dtype=None,
                       encoding='utf-8-sig',names=True)
    return data[data['variant']=='v2']


def grid():
    return [a.flatten() for a in np.meshgrid(np.radians(np.arange(-50,51,2)),
                                               np.radians(np.arange(-30,31,2)))]
