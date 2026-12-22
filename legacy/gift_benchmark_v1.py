#!/usr/bin/env python3
"""Predictive benchmark for a reduced 2D Behavioral GIFT model.

Default: synthetic positive/negative controls, NOT human evidence.
Optional: --csv with the task-compatible schema in the README.
Each prediction uses only previous outcomes and the current report/targets.
"""
from __future__ import annotations
import os
# Fast, deterministic small-matrix optimization.
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import argparse
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("Bayesian Learning", "Reinforcement Learning", "GIFT Fixed Metric",
          "GIFT Evolving Metric", "Utility + History control")
SCENARIOS = ("Bayesian control", "RL control", "History control", "Geometry control")
STATES = tuple(product((0.03, 0.08), (0.65, 1.0), (0.15, 0.35, 0.55)))
SCALES = (-1.0, -0.5, 0.0, 0.5, 1.0)
RHO = 0.83                 # retention of projected metric mode, fixed a priori
H_SCALE = 0.42             # m ∝ exp(h ψ), h=H_SCALE*(2 posterior−1)
REINFORCE = 0.04           # equilibrium projected signed prediction error source
A_MAX = H_SCALE/3 + REINFORCE
RIDGE = 0.001
MIN_GAIN = 0.005           # nats per trial, illustrative preregistration threshold
REPORT_ACCURACY = 0.75      # known design values for synthetic experiment
REWARD_ACCURACY = 0.75
COLS = ("participant", "trial", "report", "choice", "reward", "distance0", "distance1")
EPS = 1e-12

def logloss(y, p):
    p = np.clip(p, EPS, 1-EPS)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))

def evidence(x):
    return np.log(x/(1-x))

def belief_step(bpost, q, report, hazard, credibility):
    """Before choice: hazard prior, current report; no current reward or choice."""
    bprior = hazard + (1 - 2*hazard)*bpost
    llr = np.log(bprior/(1-bprior)) + credibility*evidence(REPORT_ACCURACY)*np.where(report<0, 0, 2*report-1)
    b = expit(llr)
    # RL uses the same report, via a cue-to-value update (not a Bayesian filter).
    q = q.copy()
    active = report >= 0
    target1 = np.where(report==1, REPORT_ACCURACY, 1-REPORT_ACCURACY)
    w = 0.25*credibility*active
    q[:,1] += w*(target1-q[:,1])
    q[:,0] += w*((1-target1)-q[:,0])
    return b, q

def update_after(b, q, mode, choice, reward, alpha):
    """After scoring the observed choice, reveal feedback and update all states."""
    ii = np.arange(len(choice))
    pe = reward-q[ii,choice]
    q = q.copy()
    q[ii,choice] += alpha*pe
    llr = np.log(np.clip(b,EPS,1-EPS)/np.clip(1-b,EPS,1)) + evidence(REWARD_ACCURACY)*(2*choice-1)*(2*reward-1)
    bpost = expit(llr)
    # Exact time-step solution to a' = -c*a + c*(h/3 + reinforcement projection).
    # Current report changes b first, metric responds during the interval AFTER choice.
    mode = RHO*mode + (1-RHO)*(H_SCALE*(2*bpost-1)/3 + REINFORCE*(2*choice-1)*pe)
    return bpost, q, mode

def costs(d0,d1):
    """First-order squared-distance difference and its conformal metric derivative.

    ψ(x,y) = cos(πx) - cos(πy), g=exp(2aψ)I, start x=(0,0).
    Target 0=(d0,0), target 1=(0,d1), ψ integrals = sinc(d0)-1, 1-sinc(d1).
    C= -(d1²-d0²); F = -2[d1² ∫ψ_1 - d0² ∫ψ_0].
    Squared geodesic distance is approximated to first order in a.
    """
    base = d0*d0-d1*d1
    shape = -2*(d1*d1*(1-np.sinc(d1)) + d0*d0*(1-np.sinc(d0)))
    return base, shape

# Nongeometric history comparator has the same memory, same scale grid, but no
# direction/target-dependent metric interaction. Fix its units at d0=d1=0.65.
HISTORY_SHAPE = float(costs(np.array(0.65),np.array(0.65))[1])

def generate(scenario, n, t, seed):
    """Task simulations with a latent switching 'better' option, noisy reports,
    and bandit feedback. Four controlled data-generating mechanisms. The
    Geometry control uses the SAME reduced mechanism (positive recovery test);
    History control uses context-independent hysteresis (negative control).
    No hidden state or ground-truth logits are exported to fitting.
    """
    rng = np.random.default_rng(seed)
    z = rng.integers(0,2,n)
    bpost = np.full(n, .5); q = np.full((n,2),.5); mode=np.zeros(n); prev=np.zeros(n)
    data = {c:np.empty((n,t)) for c in ("report","choice","reward","distance0","distance1")}
    # Participant heterogeneity (not an input), same distribution in all regimes.
    bias=rng.normal(0,.25,n); temp=rng.lognormal(0,.10,n)
    hazard,cred,alpha=.03,1.0,.35
    for j in range(t):
        if j: z ^= (rng.random(n)<hazard).astype(int)
        report=np.where(rng.random(n)<.60, np.where(rng.random(n)<REPORT_ACCURACY,z,1-z), -1)
        common=rng.uniform(.42,.88,n)
        d0=np.clip(common+rng.normal(0,.10,n),.25,.98)
        d1=np.clip(common+rng.normal(0,.10,n),.25,.98)
        b,q=belief_step(bpost,q,report,hazard,cred)
        base,shape=costs(d0,d1)
        bd=2*b-1; qd=q[:,1]-q[:,0]
        if scenario=="Bayesian control": utility=2.4*bd+5*base
        elif scenario=="RL control": utility=4.5*qd+5*base
        elif scenario=="History control": utility=1.8*bd+1.6*qd+5*(base+mode*HISTORY_SHAPE)
        elif scenario=="Geometry control": utility=1.8*bd+1.6*qd+5*(base+mode*shape)
        else: raise ValueError(scenario)
        p=expit(bias+temp*utility+.35*prev)
        choice=(rng.random(n)<p).astype(int)
        reward=(rng.random(n)<np.where(choice==z,REWARD_ACCURACY,1-REWARD_ACCURACY)).astype(int)
        for k,v in zip(data,(report,choice,reward,d0,d1)): data[k][:,j]=v
        bpost,q,mode=update_after(b,q,mode,choice,reward,alpha)
        prev=2*choice-1
    return pd.DataFrame({"dataset":scenario,"participant":np.repeat(np.arange(n),t),
                         "trial":np.tile(np.arange(t),n),
                         **{k:v.ravel() for k,v in data.items()}}).astype({"report":int,"choice":int,"reward":int})

def panel(df):
    """Require balanced panels; sort by participant/trial; validate data."""
    if df[list(COLS)].isna().any().any(): raise ValueError("Missing data are not supported.")
    if df.duplicated(["participant","trial"]).any(): raise ValueError("Duplicate participant/trial.")
    df=df.sort_values(["participant","trial"])
    ids=df.participant.unique()
    counts=df.groupby("participant",sort=False).size()
    if counts.nunique()!=1: raise ValueError("This version requires an equal trial count per participant.")
    n,t=len(ids),int(counts.iloc[0])
    if n<15 or t<20: raise ValueError("Use at least 15 participants and 20 trials per participant.")
    for c,allowed in [("report",[-1,0,1]),("choice",[0,1]),("reward",[0,1])]:
        if not df[c].isin(allowed).all(): raise ValueError(f"Bad values in {c}: expected {allowed}")
    if not np.isfinite(df[["distance0","distance1"]]).all().all() or not ((df[["distance0","distance1"]]>0)&(df[["distance0","distance1"]]<=1)).all().all():
        raise ValueError("Distances must be finite and in (0,1].")
    X={k:df[k].to_numpy().reshape(n,t) for k in COLS[2:]}
    for c in ("report","choice","reward"): X[c]=X[c].astype(int)
    X["trial"]=df.trial.to_numpy().reshape(n,t)
    X["ids"]=ids
    return X

def states(X, hazard, credibility, alpha):
    """Generate causal features teacher-forced by OBSERVED previous choices/rewards.
    Test is prequential one-step-ahead, not multi-step autonomous rollout.
    """
    y=X["choice"]; n,t=y.shape
    bpost=np.full(n,.5); q=np.full((n,2),.5); a=np.zeros(n)
    B=np.empty_like(y,dtype=float); R=B.copy(); A=B.copy()
    for j in range(t):
        b,q=belief_step(bpost,q,X["report"][:,j],hazard,credibility)
        B[:,j]=2*b-1; R[:,j]=q[:,1]-q[:,0]; A[:,j]=a
        bpost,q,a=update_after(b,q,a,y[:,j],X["reward"][:,j],alpha)
    assert np.max(np.abs(A))<=A_MAX+1e-10
    return B,R,A

def design(model, st, scale, base, shape, prev):
    B,R,A=st
    # Four core models have the SAME fixed utility family where applicable.
    # Fixed/evolving/control have exactly the same five fitted coefficients.
    f=[np.ones_like(prev),prev]
    if model!=MODELS[1]: f.append(B)
    if model!=MODELS[0]: f.append(R)
    if model==MODELS[2]: cost=base+scale*A_MAX*shape
    elif model==MODELS[3]: cost=base+scale*A*shape
    elif model==MODELS[4]: cost=base+scale*A*HISTORY_SHAPE
    else: cost=base
    f.append(cost)
    return np.stack(f,axis=-1)

def logistic_fit(x,y):
    x=x.reshape(-1,x.shape[-1]); y=y.ravel()
    def objective(w):
        z=x@w
        val=np.mean(np.logaddexp(0,z)-y*z)+.5*RIDGE*np.sum(w[1:]**2)
        grad=x.T@(expit(z)-y)/len(y)
        grad[1:]+=RIDGE*w[1:]
        return val,grad
    # intercept, perseveration unrestricted; belief/RL and distance-cost positive.
    bounds=[(None,None),(None,None)]+[(0,None)]*(x.shape[1]-2)
    fit=minimize(objective,np.zeros(x.shape[1]),method="L-BFGS-B",jac=True,bounds=bounds,
                 options={"maxiter":150,"ftol":1e-10,"gtol":1e-7})
    if not fit.success: raise RuntimeError(f"Optimization failed: {fit.message}")
    return fit.x

def metrics(y,p,prev):
    y=y.ravel(); p=p.ravel(); prev=prev.ravel()
    mask=prev>=0
    switch=(y[mask]!=prev[mask])
    sp=np.where(prev[mask]==0,p[mask],1-p[mask])
    pred=sp>=.5
    sensitivity=float(np.mean(pred[switch])) if switch.any() else np.nan
    specificity=float(np.mean(~pred[~switch])) if (~switch).any() else np.nan
    return {"log_loss":float(logloss(y,p).mean()),"brier":float(np.mean((y-p)**2)),
            "choice_accuracy":float(np.mean((p>=.5)==y)), "switch_accuracy":float(np.mean(pred==switch)),
            "switch_balanced_accuracy":float((sensitivity+specificity)/2),
            "switch_log_loss":float(logloss(switch,sp).mean()),
            "switch_brier":float(np.mean((switch-sp)**2)),
            "switch_prevalence":float(switch.mean()),"n_trials":int(len(y)),
            "n_switch_trials":int(mask.sum())}

def compare(df, seed, bootstrap, dataset):
    X=panel(df); y=X["choice"]; n,t=y.shape
    rng=np.random.default_rng(seed)
    perm=rng.permutation(n); n_train=n*60//100; n_val=n*20//100
    tr=perm[:n_train]; va=perm[n_train:n_train+n_val]; te=perm[n_train+n_val:]
    cut=t*70//100; early=slice(0,cut); late=slice(cut,None)
    prev=np.column_stack([np.full(n,-1),y[:,:-1]])
    prev_signed=np.where(prev<0,0,2*prev-1)
    base,shape=costs(X["distance0"],X["distance1"])
    cache={theta:states(X,*theta) for theta in STATES}
    results=[]; predictions={}; configs=[]
    for model in MODELS:
        # Same search budget for matched models: 12 state tuples × 5 scales.
        # Deduplicate unused state parameters in simpler baselines.
        candidates=[]
        if model==MODELS[0]:
            candidates=[(theta,0.0) for theta in STATES if theta[2]==STATES[0][2]]
        elif model==MODELS[1]:
            candidates=[(theta,0.0) for theta in STATES if theta[0]==STATES[0][0]]
        else: candidates=list(product(STATES,SCALES))
        best=None
        for theta,s in candidates:
            f=design(model,cache[theta],s,base,shape,prev_signed)
            w=logistic_fit(f[tr,early],y[tr,early])
            val=float(logloss(y[va,early],expit(f[va,early]@w)).mean())
            if best is None or val<best[0]: best=(val,theta,s)
        val,theta,s=best
        f=design(model,cache[theta],s,base,shape,prev_signed)
        fit_ids=np.concatenate([tr,va])
        w=logistic_fit(f[fit_ids,early],y[fit_ids,early])
        p=expit(f@w)
        k_cont=f.shape[-1]; k_grid=2 if model in MODELS[:2] else 4
        configs.append({"dataset":dataset,"model":model,"hazard":theta[0] if model!=MODELS[1] else None,
                        "credibility":theta[1],"learning_rate":theta[2] if model!=MODELS[0] else None,
                        "metric_or_memory_scale":s if model not in MODELS[:2] else None,
                        "validation_log_loss":val,"coefficients":w.tolist(),"candidate_count":len(candidates),
                        "fitted_coefficients":k_cont,"tuned_hyperparameters":k_grid})
        for name,ids,sl in [("participant-held-out",te,slice(None)),
                             ("chronological-held-out",fit_ids,late)]:
            psel=p[ids,sl]; ysel=y[ids,sl]; prv=prev[ids,sl]
            results.append({"dataset":dataset,"split":name,"model":model,"n_participants":len(ids),
                            "fitted_coefficients":k_cont,"tuned_hyperparameters":k_grid,
                            "candidate_count":len(candidates),**metrics(ysel,psel,prv)})
            predictions[(name,model)]=(ids,sl,psel)
        print(f"{dataset:18} | {model:26} | val {val:.4f}",flush=True)
    # Paired participant-cluster bootstrap, not trial-level independent resampling.
    pairs=[]
    for name in ("participant-held-out","chronological-held-out"):
        ids,sl,p_e=predictions[(name,MODELS[3])]
        ref_loss=logloss(y[ids,sl],p_e).mean(axis=1)
        draws=rng.integers(0,len(ids),(bootstrap,len(ids)))
        for model in (MODELS[0],MODELS[1],MODELS[2],MODELS[4]):
            _,_,p=predictions[(name,model)]
            gain=logloss(y[ids,sl],p).mean(axis=1)-ref_loss
            low,high=np.quantile(gain[draws].mean(axis=1),[.025,.975])
            decision=("supports meaningful gain" if low>MIN_GAIN else
                      "meaningful gain not supported" if high<MIN_GAIN else "inconclusive")
            pairs.append({"dataset":dataset,"split":name,"baseline":model,"target":MODELS[3],
                          "log_loss_gain":float(gain.mean()),"ci_low":float(low),"ci_high":float(high),
                          "min_meaningful_gain":MIN_GAIN,"decision":decision,
                          "n_participants":len(ids),"bootstrap_draws":bootstrap})
    # Detailed predictions include split status and exact observed choices, no latent truth.
    out=[]
    for (name,model),(ids,sl,p) in predictions.items():
        nn,tt=p.shape
        pp=prev[ids,sl]
        out.append(pd.DataFrame({"dataset":dataset,"split":name,"model":model,
                          "participant":np.repeat(X["ids"][ids],tt),"trial":X["trial"][ids,sl].ravel(),
                          "choice":y[ids,sl].ravel(),"p_choice1":p.ravel(),
                          "previous_choice":pp.ravel(),
                          "p_switch":np.where(pp<0,np.nan,np.where(pp==0,p,1-p)).ravel()}))
    return results,pairs,configs,pd.concat(out,ignore_index=True)

def self_test():
    # Causality: changing current and future outcomes cannot change current prediction.
    df=generate(SCENARIOS[0],15,25,123); X=panel(df)
    A=states(X,.03,1,.35)
    Y={k:v.copy() for k,v in X.items()}
    Y["choice"][:,10:]=1-Y["choice"][:,10:]
    Y["reward"][:,10:]=1-Y["reward"][:,10:]
    B=states(Y,.03,1,.35)
    for a,b in zip(A,B): np.testing.assert_allclose(a[:,:11],b[:,:11],atol=0,rtol=0)
    # Zero amplitude gives identical matched feature arrays, all histories same.
    base,shape=costs(X["distance0"],X["distance1"])
    prev=np.zeros_like(base)
    np.testing.assert_array_equal(design(MODELS[2],A,0.,base,shape,prev),
                                  design(MODELS[3],A,0.,base,shape,prev))
    np.testing.assert_array_equal(design(MODELS[3],A,0.,base,shape,prev),
                                  design(MODELS[4],A,0.,base,shape,prev))
    # Analytical sanity checks on metric and proper scores.
    assert np.exp(-2*A_MAX*2)>0
    assert np.allclose(logloss(np.array([1,0]),np.array([.5,.5])),np.log(2))
    print("Self-tests passed (causality, matched ablation, metric positivity, scoring).")

def plot_results(res, pairs, path, synthetic=True):
    held=res[res.split=="participant-held-out"]
    labels=held.dataset.unique()
    fig,ax=plt.subplots(1,2,figsize=(13,5.7),layout="constrained")
    colors=["#7c8ca2","#a0aec0","#e49c48","#16796f","#8e77b5"]
    x=np.arange(len(labels)); width=.15
    for i,m in enumerate(MODELS):
        v=[held[(held.dataset==d)&(held.model==m)].log_loss.iloc[0] for d in labels]
        ax[0].bar(x+(i-2)*width,v,width,label=m,color=colors[i])
    ax[0].set_xticks(x,labels,rotation=15,ha="right"); ax[0].set_ylabel("Log loss (nats/trial) ↓")
    ax[0].set_title("Unseen participants"); ax[0].legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,frameon=False)
    pp=pairs[(pairs.split=="participant-held-out") & pairs.baseline.isin([MODELS[2],MODELS[4]])]
    for i,m in enumerate([MODELS[2],MODELS[4]]):
        z=pp.set_index(["dataset","baseline"]).loc[[(d,m) for d in labels]]
        v=z.log_loss_gain.to_numpy(); lo=z.ci_low.to_numpy(); hi=z.ci_high.to_numpy()
        ax[1].errorbar(x+(i-.5)*.20,v,yerr=[v-lo,hi-v],marker="o",capsize=4,linestyle="none",color=colors[2+i*2],label=f"vs {m}")
    ax[1].axhline(0,color="gray",lw=1)
    ax[1].axhline(MIN_GAIN,color="#16796f",ls="--",lw=1,label="Minimum meaningful gain")
    ax[1].set_xticks(x,labels,rotation=15,ha="right"); ax[1].set_ylabel("Baseline loss − evolving loss (nats/trial) ↑")
    ax[1].set_title("Paired participant bootstrap (95% percentile CI)"); ax[1].legend(fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.20),ncol=2,frameon=False)
    fig.suptitle("Behavioral GIFT: synthetic controls (not human data)" if synthetic else "Behavioral GIFT: predictive benchmark",fontsize=15,fontweight="bold")
    fig.savefig(path,dpi=170); plt.close(fig)

def main():
    global REPORT_ACCURACY, REWARD_ACCURACY
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--csv",type=Path,help="Optional task-compatible participant data; do not mix synthetic and human data.")
    ap.add_argument("--out",type=Path,default=Path("gift_benchmark_results"))
    ap.add_argument("--participants",type=int,default=240)
    ap.add_argument("--trials",type=int,default=180)
    ap.add_argument("--seed",type=int,default=20261222)
    ap.add_argument("--bootstrap",type=int,default=3000)
    ap.add_argument("--report-accuracy",type=float,default=0.75,help="Task design P(report matches latent state) known before fitting")
    ap.add_argument("--reward-accuracy",type=float,default=0.75,help="Task design P(reward=1 | choice matches latent state) known before fitting")
    ap.add_argument("--self-test-only",action="store_true")
    args=ap.parse_args()
    REPORT_ACCURACY,REWARD_ACCURACY=args.report_accuracy,args.reward_accuracy
    if not (.5<REPORT_ACCURACY<1 and .5<REWARD_ACCURACY<1): ap.error("Task accuracies must lie strictly between 0.5 and 1.")
    if not args.csv and (args.participants<15 or args.trials<20): ap.error("Use >=15 participants and >=20 trials.")
    self_test()
    if args.self_test_only: return
    if args.bootstrap<200: ap.error("--bootstrap must be >=200")
    args.out.mkdir(parents=True,exist_ok=True)
    if args.csv:
        data=pd.read_csv(args.csv)
        missing=set(COLS)-set(data.columns)
        if missing: ap.error(f"Missing CSV columns: {sorted(missing)}")
        if "dataset" not in data: data["dataset"]="External task data"
        if data["dataset"].isna().any(): ap.error("Missing dataset label.")
        source="External user-supplied data (provenance not verified)"
    else:
        data=pd.concat([generate(s,args.participants,args.trials,args.seed+101*i)
                        for i,s in enumerate(SCENARIOS)],ignore_index=True)
        data.to_csv(args.out/"synthetic_trials.csv",index=False)
        source="Synthetic simulation controls; NOT human data."
    allr=[]; allp=[]; allc=[]; allpred=[]
    for i,(name,df) in enumerate(data.groupby("dataset",sort=False)):
        r,p,c,pred=compare(df,args.seed+10000+101*i,args.bootstrap,str(name))
        allr.extend(r); allp.extend(p); allc.extend(c); allpred.append(pred)
    res=pd.DataFrame(allr); pairs=pd.DataFrame(allp)
    res.to_csv(args.out/"metrics.csv",index=False,float_format="%.9f")
    pairs.to_csv(args.out/"paired_gains.csv",index=False,float_format="%.9f")
    pd.concat(allpred,ignore_index=True).to_csv(args.out/"heldout_predictions.csv.gz",index=False,compression="gzip")
    (args.out/"model_configs.json").write_text(json.dumps(allc,indent=2,ensure_ascii=False))
    meta={"source":source,"seed":args.seed,"bootstrap_draws":args.bootstrap,
          "split":"60/20/20 participants; early 70% trials fit/select; independent participant test all trials; chronological test last 30% of train+validation participants",
          "geometry":"single-mode linearized conformal trace projection, first-order squared-distance, not full PDE",
          "min_meaningful_logloss_gain":MIN_GAIN,"ridge":RIDGE,"rho":RHO,"amplitude_bound":A_MAX,
          "report_accuracy":REPORT_ACCURACY,"reward_accuracy":REWARD_ACCURACY,
          "model_order":MODELS}
    (args.out/"protocol.json").write_text(json.dumps(meta,indent=2))
    plot_results(res,pairs,args.out/"benchmark.png",synthetic=not args.csv)
    print("\nPARTICIPANT-HELD-OUT\n"+res[res.split=="participant-held-out"][["dataset","model","log_loss","brier","switch_accuracy","switch_balanced_accuracy"]].to_string(index=False))
    print("\nPAIRED GAIN VS FIXED AND HISTORY CONTROL\n"+pairs[(pairs.split=="participant-held-out") & pairs.baseline.isin([MODELS[2],MODELS[4]])].to_string(index=False))
    print(f"\nResults: {args.out.resolve()}")

if __name__=="__main__": main()
