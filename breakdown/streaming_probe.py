import numpy as np, sys
from scipy.special import jv
from scipy.integrate import cumulative_trapezoid
from ufm_core import Q_meter, chord_average, gauss_chebyshev2
from swirl_models import thesis_pair, image_pair, noslip_pair
def stream(alpha, g, pair, m=1, trig='cos', phase=0.0, nr=1500, nth=360):
    beta=alpha*np.exp(3j*np.pi/4); J0b=jv(0,beta)
    rr=np.linspace(1e-4,1-1e-7,nr); th=np.linspace(0,2*np.pi,nth,endpoint=False)
    R_,T_=np.meshgrid(rr,th,indexing='ij'); X=R_*np.cos(T_); Y=R_*np.sin(T_)
    Phi=lambda r: 1-jv(0,beta*r)/J0b
    def w(x,y):
        r=np.hypot(x,y); t=np.arctan2(y,x); ang=np.cos(m*t) if trig=='cos' else np.sin(m*t)
        return Phi(r)*(1+0.5*g(r)*ang)
    h=1e-6
    gx=(w(X+h,Y)-w(X-h,Y))/(2*h); gy=(w(X,Y+h)-w(X,Y-h))/(2*h)
    ux,uy=pair(X,Y)
    S=2*np.real(np.exp(-1j*phase)*(ux*gx+uy*gy)); Sb=S.mean(axis=1)
    I=cumulative_trapezoid(rr*Sb,rr,initial=0); Wp=I/rr
    W=-(cumulative_trapezoid(Wp[::-1],rr[::-1],initial=0))[::-1]
    return rr,W
def errs(rr,W):
    f=lambda x,y: np.interp(np.hypot(x,y),rr,W,right=0.0)
    Q=2*np.pi*np.trapezoid(W*rr,rr)
    yh,_=gauss_chebyshev2(4)
    pb=np.array([chord_average(lambda x,y:1-x*x-y*y,y,300) for y in yh]); ps=np.array([chord_average(f,y,400) for y in yh])
    return Q,[100*(Q_meter(f,n,n=400)[0]/Q-1) for n in (4,8)], np.linalg.cond(np.stack([pb,ps],1))
gs={'1':lambda r:np.ones_like(r),'r':lambda r:r}
if __name__=="__main__":
 for pname,pair in (("thesis",thesis_pair),):
  for gname,g in gs.items():
    for trig in ('cos','sin'):
      for a in (2,4,6,8,10,12,16,20):
        rr,W=stream(a,g,pair,trig=trig); Q,e,c=errs(rr,W)
        if abs(Q)<1e-10: print(pname,gname,trig,a,'Q~0'); continue
        rr9,W9=stream(a,g,pair,trig=trig,phase=np.pi/2); Q9=2*np.pi*np.trapezoid(W9*rr9,rr9)
        print(f"{pname} g={gname} {trig} a={a}: e4={e[0]:+.2f} e8={e[1]:+.2f} cond={c:.1f} ph90={abs(Q9/Q):.3f} signQ={np.sign(Q):+.0f}")
