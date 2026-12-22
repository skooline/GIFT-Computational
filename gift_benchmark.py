#!/usr/bin/env python3
"""Tensor-source GIFT benchmark v2. Synthetic controls, NOT human validation.
Paper II covariance contrast + Paper V belief-measure information tensor.
Flat-background, four-mode projected field response; not the full tensor PDE.
"""
from __future__ import annotations
import os
for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[key]="1"
import argparse, json, hashlib, time
from itertools import product
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BAYES="Bayesian Learning"
RL="Reinforcement Learning"
FIX="GIFT Fixed Metric"
EV="GIFT Evolving Metric"
HIST="Utility + Tensor History"
LIN="Utility x Target (linear)"
RO="GIFT Reinforcement Only"
QO="GIFT Information Only"
MODELS=(BAYES,RL,FIX,EV,HIST,LIN,RO,QO)
CORE=MODELS[:4]
MATCHED=(FIX,EV,HIST,LIN)
SCENARIOS=("Bayesian control","RL control","History control","Reinforcement geometry","Rumor geometry","Dual geometry")
STATE_GRID=tuple(product((.03,.08),("deduplicate",.75,1.0),(.20,.40)))
SCALES=(-1.,0.,1.)
RIDGE=.001
MIN_GAIN=.005
EPS=1e-12
RETENTION=.78
K2=np.array([1.,1.,4.,4.])
R_COUPLING=3.2 # fixed simulation closure; scales fitted separately
Q_COUPLING=.55
SPATIAL_EVIDENCE=.12
BELIEF_RETENTION=.48
A_CAP=.40
# Constant spatial profiles for the two equally parameterized fixed-metric terms.
FIX_R=np.array([.11,-.11,.025,-.025])
FIX_Q=np.array([.09,.09,.03,.03])
COLS=("participant","trial","report","reliability","credibility","copies","axis","lag","choice","reward","distance0","distance1")
GRID_N=8
grid=-1+(np.arange(GRID_N)+.5)*2/GRID_N
xx,yy=np.meshgrid(grid,grid,indexing="ij"); xx=xx.ravel(); yy=yy.ravel()
PHI=np.stack([np.cos(np.pi*xx),np.cos(np.pi*yy),np.cos(2*np.pi*xx),np.cos(2*np.pi*yy)],axis=1)
PROJ=PHI/(PHI**2).sum(axis=0)
CX,CY=PHI[:,0],PHI[:,1]
SX,SY=-np.pi*np.sin(np.pi*xx),-np.pi*np.sin(np.pi*yy)
NODES,WEIGHTS=np.polynomial.legendre.leggauss(10)
NODES=(NODES+1)/2; WEIGHTS=WEIGHTS/2

def ll(y,p):
    p=np.clip(p,EPS,1-EPS)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def logodds(p):
    p=np.clip(p,EPS,1-EPS)
    return np.log(p)-np.log1p(-p)

def belief_before(bpost,q,report,reliability,credibility,copies,hazard,calib):
    """Generalized Bayesian power update and cue-to-value learning; same reports."""
    active=report>=0
    # A normative alternative counts a copied rumor as ONE source observation,
    # ignores subjective credibility, and uses the known objective likelihood.
    # Other candidates represent generalized (possibly biased) power updates.
    weight_cred=np.ones_like(credibility) if calib=="deduplicate" else credibility*calib
    weight_copies=active.astype(int) if calib=="deduplicate" else copies
    evidence=np.where(active,2*report-1,0)*logodds(reliability)*weight_cred*weight_copies
    b=expit(logodds(hazard+(1-2*hazard)*bpost)+evidence)
    weight=np.where(active,1-(1-np.minimum(.25*weight_cred,.95))**weight_copies,0)
    target1=np.where(report==1,reliability,1-reliability)
    q=q.copy()
    q[:,1]+=weight*(target1-q[:,1]);q[:,0]+=weight*((1-target1)-q[:,0])
    return b,q,evidence

def feedback(b,q,y,r,alpha):
    pe=r-q[np.arange(len(y)),y]
    q=q.copy();q[np.arange(len(y)),y]+=alpha*pe
    bpost=expit(logodds(b)+(2*y-1)*(2*r-1)*logodds(.75))
    return bpost,q,pe

def info_tensor_flat(h):
    """Exact covariant Q at g=I and dm ∝ exp(H) dx dy, H=h_x cosπx+h_y cosπy.
    Returns Qxx,Qxy,Qyy on the quadrature grid. Truth is not an argument.
    """
    hx=h[:,0,None];hy=h[:,1,None]
    dx=hx*SX;dy=hy*SY; minuslap=np.pi**2*(hx*CX+hy*CY)
    iso=minuslap-dx*dx-dy*dy
    return np.stack((dx*dx+iso,dx*dy,dy*dy+iso),axis=-1)

def info_projection(h):
    """Analytic Galerkin coefficients of tr_I(Q)/4, exact on four modes."""
    hx,hy=h[:,0],h[:,1]
    return np.pi**2*np.stack((.5*hx,.5*hy,.125*hx*hx,.125*hy*hy),axis=1)

def report_measure(h, report, axis, evidence):
    """dm+ = exp(phi) dm-/Z; h stores coefficients of log measure.
    Between trials a specified forgetting step precedes receipt of the report.
    """
    hminus=BELIEF_RETENTION*h
    phi=np.zeros_like(hminus)
    phi[np.arange(len(h)),axis]=SPATIAL_EVIDENCE*evidence
    hplus=hminus+phi
    return hminus,hplus

def reinforcement_tensor(B,V,d0,d1,y,pe):
    """Paper II: C_R-C_0 for Gibbs utility covectors, F=id, beta=1.
    U0(1)-U0(0) = B+V+1.15*(d0 cosπx-d1 cosπy).
    Reward intervention r(chosen)=1.15 PE*(1+cosπ coordinate of chosen target),
    r(other)=0. Choice 0 target is x, choice 1 target is y.
    Return covariant tensor components (xx,xy,yy).
    This auxiliary smooth utility is fixed separately from fitted decision logits.
    """
    a=1.15*d0[:,None];c=-1.15*d1[:,None]
    logits=(B+V)[:,None]+a*CX+c*CY
    gx=a*SX;gy=c*SY
    p0=expit(logits);w0=p0*(1-p0)
    e=(1.15*(2*y-1)*pe)[:,None]
    xhit=(y==0)[:,None];yhit=~xhit
    logitR=logits+e*(1+xhit*CX+yhit*CY)
    rx=gx+e*xhit*SX;ry=gy+e*yhit*SY
    pr=expit(logitR);wr=pr*(1-pr)
    return np.stack((wr*rx*rx-w0*gx*gx,wr*rx*ry-w0*gx*gy,wr*ry*ry-w0*gy*gy),axis=-1)

def reinforce_projection(B,V,d0,d1,y,pe):
    T=reinforcement_tensor(B,V,d0,d1,y,pe)
    return ((T[:,:,0]+T[:,:,2])*.25)@PROJ

def equilibrium_r(B,V,d0,d1,y,pe):
    return R_COUPLING*reinforce_projection(B,V,d0,d1,y,pe)/(np.pi**2*K2)

def equilibrium_q(h):
    return Q_COUPLING*info_projection(h)/(np.pi**2*K2)

def arrive(aR,aQ,h,report,axis,evidence,lag):
    """Report changes m, not g. Evolve during known delay before choice.
    Exact scalar time step for the frozen flat-source projected response.
    R decays during report-only delay (no new reinforcement).
    """
    hm,hp=report_measure(h,report,axis,evidence)
    r=RETENTION**(lag[:,None]*K2)
    eqQ=equilibrium_q(hp)
    return r*aR,r*aQ+(1-r)*eqQ,hp,eqQ,info_projection(hp)-info_projection(hm)

def advance(aR,aQ,eqR,eqQ):
    r=RETENTION**K2
    return r*aR+(1-r)*eqR, r*aQ+(1-r)*eqQ

def limit_mode(a):
    """Fixed near-flat norm cap, saturating only if ||a||_1 > A_CAP."""
    norm=np.abs(a).sum(axis=-1,keepdims=True)
    return a*np.minimum(1,A_CAP/np.maximum(norm,EPS))

def cost_basis(d0,d1):
    d0sq=d0*d0;d1sq=d1*d1
    F=2*np.stack([d0sq*np.sinc(d0)-d1sq,d0sq-d1sq*np.sinc(d1),
                  d0sq*np.sinc(2*d0)-d1sq,d0sq-d1sq*np.sinc(2*d1)],axis=-1)
    return d0sq-d1sq,F

REF_F=cost_basis(np.array(.65),np.array(.65))[1]

def path_basis(d):
    x=d[...,None]*NODES
    return np.stack((np.cos(np.pi*x),np.cos(2*np.pi*x)),axis=-1)

def metric_cost(d0,d1,a,pre=None):
    """Exact conformal axis-path lengths via 10-point quadrature, squared.
    Path costs, not a certified global geodesic minimum.
    """
    b0,b1=pre if pre is not None else (path_basis(d0),path_basis(d1))
    u0=a[...,0,None]*b0[...,0]+a[...,2,None]*b0[...,1]+(a[...,1]+a[...,3])[...,None]
    u1=a[...,1,None]*b1[...,0]+a[...,3,None]*b1[...,1]+(a[...,0]+a[...,2])[...,None]
    l0=d0*np.sum(np.exp(u0)*WEIGHTS,axis=-1);l1=d1*np.sum(np.exp(u1)*WEIGHTS,axis=-1)
    return l0*l0-l1*l1

def generate(scenario,n,t,seed):
    rng=np.random.default_rng(seed);z=rng.integers(0,2,n)
    bpost=np.full(n,.5);q=np.full((n,2),.5);aR=np.zeros((n,4));aQ=aR.copy();h=np.zeros((n,2));prev=np.zeros(n)
    data={c:np.empty((n,t)) for c in COLS[2:]}
    truth_audit=np.empty((n,t),dtype=int)
    bias=rng.normal(0,.25,n);temperature=rng.lognormal(0,.10,n)
    for j in range(t):
        if j:z^=(rng.random(n)<.03).astype(int)
        active=rng.random(n)<.65
        reliability=np.where(rng.random(n)<.5,.80,.55)
        # Assigned credibility deliberately independent of actual source reliability.
        cred=np.where(rng.random(n)<.5,.65,1.35)
        copies=np.where(active,np.where(rng.random(n)<.5,1,3),0)
        report=np.where(active,np.where(rng.random(n)<reliability,z,1-z),-1)
        axis=rng.integers(0,2,n);lag=rng.choice([0,1,3],n)
        common=rng.uniform(.33,.90,n);d0=np.clip(common+rng.normal(0,.10,n),.25,.98);d1=np.clip(common+rng.normal(0,.10,n),.25,.98)
        b,q,evidence=belief_before(bpost,q,report,reliability,cred,copies,.03,1.)
        ar,aq,h,eqQ,J=arrive(aR,aQ,h,report,axis,evidence,lag)
        B=2*b-1;V=q[:,1]-q[:,0];base,_=cost_basis(d0,d1)
        if scenario=="Bayesian control": U=2.4*B+5*base
        elif scenario=="RL control":U=4.5*V+5*base
        elif scenario=="History control": U=1.8*B+1.6*V+5*(base+limit_mode(ar+aq)@REF_F)
        else:
            a={"Reinforcement geometry":ar,"Rumor geometry":aq,"Dual geometry":ar+aq}[scenario]
            U=1.8*B+1.6*V+5*metric_cost(d0,d1,limit_mode(a))
        y=(rng.random(n)<expit(bias+temperature*U+.35*prev)).astype(int)
        reward=(rng.random(n)<np.where(y==z,.75,.25)).astype(int)
        bpost,q,pe=feedback(b,q,y,reward,.40)
        eqR=equilibrium_r(B,V,d0,d1,y,pe)
        aR,aQ=advance(ar,aq,eqR,eqQ);prev=2*y-1
        vals=(report,reliability,cred,copies,axis,lag,y,reward,d0,d1)
        for k,v in zip(data,vals):data[k][:,j]=v
        truth_audit[:,j]=np.where(report<0,-1,(report==z).astype(int))
    return pd.DataFrame({"dataset":scenario,"participant":np.repeat(np.arange(n),t),"trial":np.tile(np.arange(t),n),**{k:v.ravel() for k,v in data.items()},"audit_report_truth":truth_audit.ravel()}).astype({k:int for k in ("report","copies","axis","lag","choice","reward")})

def panel(df):
    if df[list(COLS)].isna().any().any() or df.duplicated(["participant","trial"]).any():raise ValueError("Missing or duplicate participant/trial")
    df=df.sort_values(["participant","trial"]);ids=df.participant.unique();counts=df.groupby("participant",sort=False).size()
    if counts.nunique()!=1:raise ValueError("Balanced complete panels required")
    n,t=len(ids),int(counts.iloc[0])
    if n<15 or t<20:raise ValueError("Use >=15 participants and >=20 trials")
    for k,ok in [("report",[-1,0,1]),("axis",[0,1]),("lag",[0,1,3]),("choice",[0,1]),("reward",[0,1]),("copies",[0,1,2,3])]:
        if not df[k].isin(ok).all():raise ValueError(f"Bad value in {k}")
    if not ((df.reliability>.5)&(df.reliability<1)&(df.credibility>=0)&(df.credibility<=1.35)).all():raise ValueError("Invalid reliability/credibility")
    if not ((df.distance0>0)&(df.distance0<=1)&(df.distance1>0)&(df.distance1<=1)).all():raise ValueError("Distances in (0,1] required")
    if not ((df.report<0)==(df.copies==0)).all():raise ValueError("Copies must be zero iff no report")
    X={k:df[k].to_numpy().reshape(n,t) for k in COLS[2:]}
    for k in ("report","copies","axis","lag","choice","reward"):X[k]=X[k].astype(int)
    X["trial"]=df.trial.to_numpy().reshape(n,t);X["ids"]=ids
    # Optional truth label is ONLY a post-hoc evaluation subgroup, never used by states/design/fit.
    if "audit_report_truth" in df:
        if not df.audit_report_truth.isin([-1,0,1]).all(): raise ValueError("Invalid audit truth label")
        X["audit_report_truth"]=df.audit_report_truth.to_numpy().reshape(n,t)
    return X

def states(X,hazard,calib,alpha):
    """Causal, teacher-forced features, computed before revealing current outcome."""
    y=X["choice"];n,t=y.shape
    bp=np.full(n,.5);q=np.full((n,2),.5);ar=np.zeros((n,4));aq=ar.copy();h=np.zeros((n,2))
    B=np.empty((n,t));V=B.copy();AR=np.empty((n,t,4));AQ=AR.copy()
    jnorm=np.empty((n,t));tnorm=jnorm.copy()
    # Feedback updates are causal; projection may be batched only within trial.
    for j in range(t):
        b,q,e=belief_before(bp,q,X["report"][:,j],X["reliability"][:,j],X["credibility"][:,j],X["copies"][:,j],hazard,calib)
        ar,aq,h,eqQ,J=arrive(ar,aq,h,X["report"][:,j],X["axis"][:,j],e,X["lag"][:,j])
        B[:,j]=2*b-1;V[:,j]=q[:,1]-q[:,0];AR[:,j]=ar;AQ[:,j]=aq
        bp,q,pe=feedback(b,q,y[:,j],X["reward"][:,j],alpha)
        projR=reinforce_projection(B[:,j],V[:,j],X["distance0"][:,j],X["distance1"][:,j],y[:,j],pe)
        ar,aq=advance(ar,aq,R_COUPLING*projR/(np.pi**2*K2),eqQ)
        jnorm[:,j]=np.linalg.norm(J,axis=1);tnorm[:,j]=np.linalg.norm(projR,axis=1)
    return B,V,AR,AQ,jnorm,tnorm

def design(model,st,scales,X,prev,base,F,pre):
    B,V,AR,AQ,*_=st
    features=[np.ones_like(prev),prev]
    if model!=RL: features.append(B)
    if model!=BAYES:features.append(V)
    sr,sq=scales
    if model in (BAYES,RL):cost=base
    elif model==FIX:
        a=limit_mode(np.broadcast_to(sr*FIX_R+sq*FIX_Q,AR.shape))
        cost=metric_cost(X["distance0"],X["distance1"],a,pre)
    else:
        a=limit_mode(sr*AR+sq*AQ)
        if model==HIST:cost=base+a@REF_F
        elif model==LIN:cost=base+np.sum(a*F,axis=-1)
        else:cost=metric_cost(X["distance0"],X["distance1"],a,pre)
    return np.stack(features+[cost],axis=-1)

def fit(x,y):
    x=x.reshape(-1,x.shape[-1]);y=y.ravel()
    def obj(w):
        z=x@w;grad=x.T@(expit(z)-y)/len(y);grad[1:]+=RIDGE*w[1:]
        return np.mean(np.logaddexp(0,z)-y*z)+.5*RIDGE*np.sum(w[1:]**2),grad
    res=minimize(obj,np.zeros(x.shape[-1]),jac=True,method="L-BFGS-B",bounds=[(None,None)]*2+[(0,None)]*(x.shape[-1]-2),options={"maxiter":150,"ftol":1e-10,"gtol":1e-7})
    if not res.success:raise RuntimeError(res.message)
    return res.x

def scores(y,p,prev):
    y=y.ravel();p=p.ravel();prev=prev.ravel();mask=prev>=0
    sw=y[mask]!=prev[mask];ps=np.where(prev[mask]==0,p[mask],1-p[mask]);hat=ps>=.5
    sens=np.mean(hat[sw]) if sw.any() else np.nan;spec=np.mean(~hat[~sw]) if (~sw).any() else np.nan
    return dict(log_loss=float(ll(y,p).mean()),brier=float(((y-p)**2).mean()),choice_accuracy=float(((p>=.5)==y).mean()),switch_accuracy=float((sw==hat).mean()),switch_balanced_accuracy=float((sens+spec)/2),switch_log_loss=float(ll(sw,ps).mean()),switch_brier=float(((sw-ps)**2).mean()),switch_prevalence=float(sw.mean()),n_trials=len(y),n_switch_trials=int(mask.sum()))

def compare(df,seed,boot,dataset,detail=False):
    X=panel(df);y=X["choice"];n,t=y.shape
    rng=np.random.default_rng(seed);perm=rng.permutation(n);ntr=n*60//100;nv=n*20//100
    tr=perm[:ntr];va=perm[ntr:ntr+nv];te=perm[ntr+nv:];fitids=np.r_[tr,va];cut=t*70//100
    early=slice(0,cut);late=slice(cut,None)
    prev=np.column_stack([np.full(n,-1),y[:,:-1]]);prevsign=np.where(prev<0,0,2*prev-1)
    base,F=cost_basis(X["distance0"],X["distance1"]);pre=(path_basis(X["distance0"]),path_basis(X["distance1"]))
    cache={theta:states(X,*theta) for theta in STATE_GRID}
    best={m:None for m in MODELS};nc={m:0 for m in MODELS}
    # Evaluate evolving metric designs once and share its subset fits with ablations.
    for theta,st in cache.items():
        if theta[2]==STATE_GRID[0][2]:
            m=BAYES;f=design(m,st,(0,0),X,prevsign,base,F,pre);w=fit(f[tr,early],y[tr,early]);val=ll(y[va,early],expit(f[va,early]@w)).mean();nc[m]+=1
            if best[m] is None or val<best[m][0]:best[m]=(val,theta,(0.,0.))
        if theta[0]==STATE_GRID[0][0]:
            m=RL;f=design(m,st,(0,0),X,prevsign,base,F,pre);w=fit(f[tr,early],y[tr,early]);val=ll(y[va,early],expit(f[va,early]@w)).mean();nc[m]+=1
            if best[m] is None or val<best[m][0]:best[m]=(val,theta,(0.,0.))
        for s in product(SCALES,repeat=2):
            for m in MATCHED:
                f=design(m,st,s,X,prevsign,base,F,pre);w=fit(f[tr,early],y[tr,early]);val=ll(y[va,early],expit(f[va,early]@w)).mean();nc[m]+=1
                if best[m] is None or val<best[m][0]:best[m]=(val,theta,s)
                # Same source-subset fit, no additional search advantage.
                if m==EV:
                    for abb,allowed in [(RO,s[1]==0),(QO,s[0]==0)]:
                        if allowed:
                            nc[abb]+=1
                            if best[abb] is None or val<best[abb][0]:best[abb]=(val,theta,s)
    results=[];preds={};configs=[];diagnostics=[];subgroups=[]
    for m in MODELS:
        val,theta,s=best[m];st=cache[theta];f=design(m,st,s,X,prevsign,base,F,pre)
        w=fit(f[fitids,early],y[fitids,early]);p=expit(f@w);kp=2 if m in (BAYES,RL) else 4 if m in MATCHED else 3
        configs.append(dict(dataset=dataset,model=m,hazard=theta[0] if m!=RL else None,credibility_calibration=theta[1],learning_rate=theta[2] if m!=BAYES else None,reinforcement_scale=s[0],information_scale=s[1],validation_log_loss=float(val),coefficients=w.tolist(),fitted_coefficients=f.shape[-1],tuned_hyperparameters=kp,candidate_count=nc[m]))
        for split,ids,sl in [("participant-held-out",te,slice(None)),("chronological-held-out",fitids,late)]:
            pp=p[ids,sl];yy=y[ids,sl];pr=prev[ids,sl]
            results.append(dict(dataset=dataset,split=split,model=m,n_participants=len(ids),fitted_coefficients=f.shape[-1],tuned_hyperparameters=kp,candidate_count=nc[m],**scores(yy,pp,pr)))
            preds[(split,m)]=(ids,sl,pp)
            if split=="participant-held-out":
                groups=[("all",np.ones_like(yy,dtype=bool)),("report lag 0",(X["report"][ids,sl]>=0)&(X["lag"][ids,sl]==0)),("report lag 3",(X["report"][ids,sl]>=0)&(X["lag"][ids,sl]==3)),("repeated rumor",(X["report"][ids,sl]>=0)&(X["copies"][ids,sl]==3)),("no report",X["report"][ids,sl]<0)]
                if "audit_report_truth" in X:
                    groups += [("accurate report (audit only)",X["audit_report_truth"][ids,sl]==1),("false report (audit only)",X["audit_report_truth"][ids,sl]==0)]
                for label,mask in groups:
                    if mask.any():subgroups.append(dict(dataset=dataset,model=m,group=label,**scores(yy[mask],pp[mask],pr[mask])))
        if m==EV:
            _,_,aR,aQ,J,T=st;raw=s[0]*aR+s[1]*aQ;a=limit_mode(raw)
            u=a[te]@PHI.T; curvature=np.pi**2*np.exp(-2*u)*((a[te]*K2)@PHI.T)
            diagnostics.append(dict(dataset=dataset,mean_abs_gaussian_curvature=float(np.abs(curvature).mean()),max_abs_gaussian_curvature=float(np.abs(curvature).max()),reinforcement_scale=s[0],information_scale=s[1],mean_projected_T=float(T[te].mean()),mean_projected_J=float(J[te].mean()),mean_R_mode_norm=float(np.linalg.norm(s[0]*aR[te],axis=-1).mean()),mean_Q_mode_norm=float(np.linalg.norm(s[1]*aQ[te],axis=-1).mean()),max_l1_mode=float(np.abs(a[te]).sum(axis=-1).max()),cap_rate=float((np.abs(raw[te]).sum(axis=-1)>A_CAP).mean()),min_eigenvalue_lower_bound=float(np.exp(-2*np.abs(a[te]).sum(axis=-1).max()))))
        print(f"  {m:26} validation={val:.4f}, scales={s}, candidates={nc[m]}",flush=True)
    pairs=[]
    for split in ("participant-held-out","chronological-held-out"):
        ids,sl,p=preds[(split,EV)];ref=ll(y[ids,sl],p).mean(axis=1);draws=rng.integers(0,len(ids),(boot,len(ids)))
        for m in MODELS:
            if m==EV:continue
            _,_,p0=preds[(split,m)];d=ll(y[ids,sl],p0).mean(axis=1)-ref;lo,hi=np.quantile(d[draws].mean(axis=1),[.025,.975])
            pairs.append(dict(dataset=dataset,split=split,baseline=m,target=EV,log_loss_gain=float(d.mean()),ci_low=float(lo),ci_high=float(hi),min_meaningful_gain=MIN_GAIN,decision="supports meaningful gain" if lo>MIN_GAIN else "meaningful gain not supported" if hi<MIN_GAIN else "inconclusive",n_participants=len(ids),bootstrap_draws=boot))
    out=[]
    if detail:
        for (split,m),(ids,sl,p) in preds.items():
            nt=p.shape[1];pr=prev[ids,sl]
            out.append(pd.DataFrame(dict(dataset=dataset,split=split,model=m,participant=np.repeat(X["ids"][ids],nt),trial=X["trial"][ids,sl].ravel(),choice=y[ids,sl].ravel(),p_choice1=p.ravel(),previous_choice=pr.ravel(),p_switch=np.where(pr<0,np.nan,np.where(pr==0,p,1-p)).ravel())))
    return results,pairs,configs,diagnostics,subgroups,out

def self_test():
    # Exact flat Q projection (quadrature vs analytic), and report jump identity.
    h=np.array([[.17,-.24],[-.31,.19]])
    Q=info_tensor_flat(h)
    np.testing.assert_allclose((Q[:,:,0]+Q[:,:,2])@PROJ/4,info_projection(h),atol=1e-12)
    phi=np.array([[.11,.23],[-.16,.09]])
    h1=h+phi;dfx=-h[:,0,None]*SX;dfy=-h[:,1,None]*SY;px=phi[:,0,None]*SX;py=phi[:,1,None]*SY
    lap_phi=-np.pi**2*(phi[:,0,None]*CX+phi[:,1,None]*CY)
    iso=-lap_phi+2*(dfx*px+dfy*py)-px*px-py*py
    J=np.stack((-2*dfx*px+px*px+iso,-dfx*py-dfy*px+px*py,-2*dfy*py+py*py+iso),axis=-1)
    np.testing.assert_allclose(info_tensor_flat(h1)-Q,J,atol=1e-12)
    # No reward intervention gives precisely zero tensor.
    args=(np.array([.3,-.3]),np.array([.1,.2]),np.array([.4,.9]),np.array([.6,.7]),np.array([0,1]))
    np.testing.assert_allclose(reinforcement_tensor(*args,np.zeros(2)),0,atol=1e-12)
    # Direct finite expectation for generic covectors verifies covariance formula.
    p=np.array([.21,.79]);v=np.array([[.2,-.4],[1.2,.6]]);centered=v-p@v
    np.testing.assert_allclose(np.einsum("i,ij,ik->jk",p,centered,centered),p.prod()*np.outer(v[1]-v[0],v[1]-v[0]))
    # Report-only event with zero elapsed time does not jump metric.
    a=np.array([[.1,.02,0,0],[0,0,.05,.02]])
    ar,aq,*_=arrive(a,a,h,np.array([1,0]),np.array([0,1]),np.array([1.,-1.]),np.zeros(2))
    np.testing.assert_array_equal(ar,a);np.testing.assert_array_equal(aq,a)
    # Causal: changing current and future choices/rewards cannot affect pre-choice features.
    df=generate("Dual geometry",15,25,7);X=panel(df);S=states(X,.03,1.,.4)
    Y={k:v.copy() for k,v in X.items()};Y["choice"][:,10:]=1-Y["choice"][:,10:];Y["reward"][:,10:]=1-Y["reward"][:,10:]
    Z=states(Y,.03,1.,.4)
    for x,z in zip(S[:4],Z[:4]):np.testing.assert_allclose(x[:,:11],z[:,:11],atol=0,rtol=0)
    base,F=cost_basis(X["distance0"],X["distance1"]);pre=(path_basis(X["distance0"]),path_basis(X["distance1"]))
    f0=design(FIX,S,(0,0),X,np.zeros_like(base),base,F,pre)
    for m in MATCHED[1:]:np.testing.assert_allclose(f0,design(m,S,(0,0),X,np.zeros_like(base),base,F,pre),atol=1e-12)
    # Exact path quadrature and linear comparator agree to first order around flat.
    d0=np.array([.4,.7]);d1=np.array([.5,.8]);bb,ff=cost_basis(d0,d1);aa=np.array([[.1,.2,-.1,.02],[.2,-.1,.03,.1]])*1e-5
    np.testing.assert_allclose(metric_cost(d0,d1,aa),bb+np.sum(aa*ff,axis=-1),atol=1e-10,rtol=0)
    # Deduplicating Bayesian update treats repeated copies of one rumor identically.
    r=np.array([1,1]);_,_,e=belief_before(np.full(2,.5),np.full((2,2),.5),r,np.array([.8,.8]),np.array([.65,1.35]),np.array([1,3]),.03,"deduplicate")
    np.testing.assert_array_equal(e[0],e[1])
    print("Self-tests passed: Q/J, covariance, zero intervention, event continuity, causality, matched null, path derivative, rumor deduplication",flush=True)

def plot_results(r,g,out,synthetic=True):
    x=r[r.split=="participant-held-out"];s=list(x.dataset.unique())
    fig,ax=plt.subplots(1,2,figsize=(14,6),layout="constrained")
    loc=np.arange(len(s));display=[z.replace(" control","\ncontrol").replace(" geometry","\ngeometry") for z in s];width=.16;colors=["#6b7280","#9ca3af","#d97706","#0d9488","#7c3aed","#2563eb"]
    for i,m in enumerate(MODELS[:6]):
        v=x[x.model==m].set_index("dataset").loc[s].log_loss
        ax[0].bar(loc+(i-2.5)*width,v,width,color=colors[i],label=m)
    ax[0].set_xticks(loc,display,fontsize=9);ax[0].set_ylabel("Held-out log loss (nats/trial)");ax[0].legend(loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,fontsize=8,frameon=False)
    for i,m in enumerate((FIX,HIST,LIN,RO,QO)):
        z=g[(g.split=="participant-held-out")&(g.baseline==m)].set_index("dataset").loc[s];v=z.log_loss_gain.to_numpy()
        ax[1].errorbar(loc+(i-2)*.13,v,yerr=[v-z.ci_low.to_numpy(),z.ci_high.to_numpy()-v],fmt="o",ms=4,capsize=3,label=m)
    ax[1].axhline(0,color="gray",lw=1);ax[1].axhline(MIN_GAIN,color="#d97706",ls="--",lw=1,label="Practical threshold")
    ax[1].set_xticks(loc,display,fontsize=9);ax[1].set_ylabel("Comparator − evolving log loss");ax[1].legend(loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,fontsize=8,frameon=False)
    ax[0].set_title("Core comparisons + matched controls");ax[1].set_title("Paired participant bootstrap (95% intervals)")
    fig.suptitle("GIFT tensor-source benchmark — synthetic controls" if synthetic else "GIFT tensor-source benchmark — external task data",fontsize=15,fontweight="bold");fig.savefig(out,dpi=170);plt.close(fig)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv",type=Path);ap.add_argument("--out",type=Path,default=Path("tensor_results"))
    ap.add_argument("--participants",type=int,default=180);ap.add_argument("--trials",type=int,default=150)
    ap.add_argument("--seed",type=int,default=20261225);ap.add_argument("--bootstrap",type=int,default=3000)
    ap.add_argument("--scenario",choices=SCENARIOS,action="append");ap.add_argument("--self-test-only",action="store_true")
    ap.add_argument("--save-predictions",action="store_true",help="Write detailed heldout predictions; synthetic inputs always written for generated data")
    args=ap.parse_args();self_test()
    if args.self_test_only:return
    if args.bootstrap<200:ap.error("--bootstrap >=200")
    if not args.csv and (args.participants<15 or args.trials<20):ap.error("Use >=15 participants and >=20 trials")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.csv:
        data=pd.read_csv(args.csv);missing=set(COLS)-set(data.columns)
        if missing:ap.error(f"Missing CSV columns: {missing}")
        if "dataset" not in data:data["dataset"]="External task-compatible data"
        if data["dataset"].isna().any():ap.error("Missing dataset")
    else:
        chosen=args.scenario or SCENARIOS
        data=pd.concat([generate(s,args.participants,args.trials,args.seed+101*SCENARIOS.index(s)) for s in chosen],ignore_index=True)
        data.to_csv(args.out/"synthetic_trials.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    out=[[] for _ in range(6)]
    for i,(name,df) in enumerate(data.groupby("dataset",sort=False)):
        start=time.monotonic();print(f"Starting {name}",flush=True)
        idx=SCENARIOS.index(name) if not args.csv else i
        block=compare(df,args.seed+10000+101*idx,args.bootstrap,str(name),args.save_predictions)
        for a,b in zip(out,block):a.extend(b)
        print(f"Completed {name} in {time.monotonic()-start:.1f}s",flush=True)
    r,g,configs,d,sub,pred=out
    rdf,gdf=pd.DataFrame(r),pd.DataFrame(g)
    for name,tab in [("metrics",rdf),("paired_gains",gdf),("tensor_diagnostics",pd.DataFrame(d)),("report_subgroups",pd.DataFrame(sub))]:
        tab.to_csv(args.out/f"{name}.csv",index=False,float_format="%.9f")
    (args.out/"model_configs.json").write_text(json.dumps(configs,indent=2))
    if pred:pd.concat(pred,ignore_index=True).to_csv(args.out/"heldout_predictions.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    meta=dict(source="external task-compatible input, provenance unverified" if args.csv else "synthetic controls only",seed=args.seed,participants_per_regime=args.participants if not args.csv else None,trials_per_regime_participant=args.trials if not args.csv else None,
      bootstrap=args.bootstrap,core_models=CORE,matched_models=MATCHED,source_ablations=(RO,QO),
      split="60/20/20 participants; early floor(70%) fit/select; unseen participant and later dev trials; prequential",
      state_grid=STATE_GRID,source_scales=SCALES,grid_n=GRID_N,retention=RETENTION,q_coupling=Q_COUPLING,r_coupling=R_COUPLING,
      spatial_evidence=SPATIAL_EVIDENCE,belief_retention=BELIEF_RETENTION,amplitude_cap=A_CAP,ridge=RIDGE,minimum_gain=MIN_GAIN,
      geometry="four-mode conformal flat-background trace projection with exact flat Q, Gibbs covariance contrast and axis-path quadrature; not full PDE")
    (args.out/"protocol.json").write_text(json.dumps(meta,indent=2))
    plot_results(rdf,gdf,args.out/"benchmark.png",synthetic=not args.csv)
    print(rdf[(rdf.split=="participant-held-out")][["dataset","model","log_loss","brier","switch_accuracy","switch_balanced_accuracy"]].to_string(index=False),flush=True)

if __name__=="__main__":main()
