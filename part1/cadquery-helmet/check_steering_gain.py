import numpy as np
k=2*np.pi/3.0
def gain(pos,D,tgt,sub=7):
    n=-pos/np.linalg.norm(pos,axis=1)[:,None]; r=D/2
    g=(np.arange(sub)+.5)/sub*2-1; U,V=np.meshgrid(g,g); m=U**2+V**2<=1; U,V=U[m]*r,V[m]*r
    dA=np.pi*r*r/len(U)
    tot=0
    for p,nn in zip(pos,n):
        a=np.cross(nn,[0.3,0.5,0.8]); a/=np.linalg.norm(a); b=np.cross(nn,a)
        pts=p+U[:,None]*a+V[:,None]*b
        ph=np.exp(1j*k*np.linalg.norm(p-tgt))          # ONE phase per element
        rr=np.linalg.norm(pts-tgt,axis=1)
        tot+=ph*(1j*k/(2*np.pi)*np.exp(-1j*k*rr)/rr).sum()*dA
    return abs(tot)
for name,f,D in (("v3","/mnt/project-files/science-fair/3d-model/SONIC-EEG-Ablate/cad_element_layout.csv",9.0),("v3.1","src/out_ablate/cad_element_layout.csv",10.0)):
    pos=np.loadtxt(f,delimiter=",",skiprows=1)[:,1:4]
    g0=gain(pos,D,np.zeros(3))
    out=[]
    for off in ([10,0,0],[20,0,0],[25,0,0],[0,0,15],[0,0,-15]):
        out.append(gain(pos,D,np.array(off,float))/g0)
    print(name,f"G={g0:.1f}","side10/20/25, axial +15/-15:",np.round(out,2), "-> element MPa at side 20:", round(31.2/(0.4*g0*out[1]),2))
