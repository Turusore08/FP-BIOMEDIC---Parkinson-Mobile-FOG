"""Mask-aware, modular Stage 3 biomechanical features.

Temporal windows use same-trial earlier history only; labels are never read.
Input ``xy_clean_norm`` may itself use future gap interpolation and trial-wide
bbox scaling, so the upstream representation is not strictly causal.
"""
from __future__ import annotations
from collections import defaultdict
from typing import Any
import numpy as np
from .data_loader import WindowedPoseDataset
_EPS = 1e-6


def _rowsum(x):
    x=np.asarray(x,float)
    return np.where(np.isfinite(x).any(axis=1),np.nansum(x,axis=1),np.nan)
def _stats(x):
    x=np.asarray(x,float); x=x[np.isfinite(x)]
    return (float(x.mean()),float(x.std()),float(np.quantile(x,.9)),float(np.quantile(x,.1))) if x.size else (np.nan,)*4

def _spectrum(x, fps):
    x=np.asarray(x,float); ok=np.isfinite(x)
    if ok.sum()<max(6,len(x)//2) or fps<=0:return np.nan,np.nan,np.nan
    ids=np.flatnonzero(ok); x=np.interp(np.arange(len(x)),ids,x[ids]); x-=x.mean(); win=np.hanning(len(x))
    z=np.fft.rfft(x*win); power=(z.real*z.real+z.imag*z.imag)/max((win*win).sum(),_EPS); f=np.fft.rfftfreq(len(x),1/fps)
    return float(power[(f>=.5)&(f<3)].sum()),float(power[(f>=3)&(f<=8)].sum()),float(power[f>0].sum())

def _slope(x):
    x=np.asarray(x,float); ok=np.isfinite(x)
    return float(np.polyfit(np.flatnonzero(ok),x[ok],1)[0]) if ok.sum()>1 else np.nan

def _corr(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);ok=np.isfinite(a)&np.isfinite(b)
    return float(np.corrcoef(a[ok],b[ok])[0,1]) if ok.sum()>=4 and np.std(a[ok])>1e-12 and np.std(b[ok])>1e-12 else np.nan

def _ac(x):
    x=np.asarray(x,float);ok=np.isfinite(x)
    if ok.sum()<30:return np.nan,np.nan
    x=np.where(ok,x,np.nanmean(x));x-=x.mean();den=x@x
    if den<=1e-12:return np.nan,np.nan
    vals=[(float(x[:-lag]@x[lag:]/den),lag) for lag in range(10,min(45,len(x)-1)+1)]
    c,l=max(vals,key=lambda z:z[0]);return c,l/30.

def _names(j):
    q=["valid_frac","imputed_frac","mean_conf","min_conf","complete_frame_frac","longest_incomplete_run_frac","usable_flag"]
    q += [f"{v}_{n}" for n in j for v in ("valid_frac","imputed_frac","mean_conf")]
    if len(j)==8:q += ["foot_valid_frac","foot_imputed_frac","foot_mean_conf","foot_complete_frame_frac"]
    fe2=["ankle_speed_drop_ratio","ankles_dist_collapse","FI_gated_surge","ema3_speed_slope","pre_window_was_moving_flag","history_avail_frac"]
    fe2 += [f"{v}_lag{lag}" for lag in (1,2,3) for v in ("ankle_speed_mean","ankles_dist_range","FI_gated","moving_flag")]
    if len(j)==8:fe2 += ["heel_speed_drop_ratio","foot_pitch_speed_drop_ratio","heel_lift_change","toe_still_heel_moving"]
    fe3=["left_heel_speed_mean","left_heel_speed_std","left_heel_speed_p90","left_heel_accel_mean","left_heel_accel_std","left_heel_accel_p90","right_heel_speed_mean","right_heel_speed_std","right_heel_speed_p90","right_heel_accel_mean","right_heel_accel_std","right_heel_accel_p90","heel_to_toe_speed_ratio","left_foot_pitch_mean","left_foot_pitch_vel_mean","left_foot_pitch_vel_std","left_heel_vy_fi_gated","left_heel_vy_p_fog","left_pitch_vel_fi_gated","left_pitch_vel_p_fog","right_foot_pitch_mean","right_foot_pitch_vel_mean","right_foot_pitch_vel_std","right_heel_vy_fi_gated","right_heel_vy_p_fog","right_pitch_vel_fi_gated","right_pitch_vel_p_fog","left_toe_speed_mean","right_toe_speed_mean","heel_lift_asymmetry","foot_pitch_asymmetry","bilateral_heel_speed_ratio"]
    fe4=["bbox_cx_speed_mean","bbox_cx_speed_p90","bbox_cy_speed_mean","bbox_ar_mean","bbox_ar_std","bbox_ar_slope","ankle_lr_crossover_rate","signed_ankles_dx_slope","foreshortening_ratio","bbox_cx_slope","bbox_cy_slope","bbox_width_mean","bbox_height_mean","bbox_area_mean","bbox_area_slope","bbox_valid_frac"]
    fe5=["ankle_vy_stride_autocorr_peak","ankle_vy_stride_period_sec","ankles_dx_stride_autocorr_peak","ankles_dx_stride_period_sec","bilateral_antiphase_score","left_ankle_vy_ac_peak","right_ankle_vy_ac_peak","ankle_vy_lag0_corr","ankles_dx_time_corr","ankle_speed_symmetry","stride_period_agreement","coordination_valid_frac"]
    fe6=["rel_patient_ankle_speed","rel_patient_knee_speed","rel_patient_stride_range","patient_ankle_p85","patient_knee_p85","patient_stride_p85","patient_moving_history_count","patient_warmup_complete","rel_ankle_speed_log","rel_knee_speed_log"]
    if len(j)==8:fe6 += ["rel_patient_heel_speed","patient_heel_p85"]
    return {"Q_only":q,"FE2":fe2,"FE3":fe3 if len(j)==8 else [],"FE4":fe4,"FE5":fe5,"FE6":fe6}

def extract_stage3_features(dataset: WindowedPoseDataset, *, bbox_windows=None, fps=30.0):
    """Return ``(blocks, metadata)``; fixed conservative quiet/moving thresholds are .01/.02 units/s."""
    xy=np.asarray(dataset.xy,float); valid=np.asarray(dataset.valid_mask,bool)&np.isfinite(xy).all(axis=-1); imp=np.asarray(dataset.imputed_mask,bool)&valid
    conf=np.asarray(dataset.conf,float); w,n,j,_=xy.shape; joints=tuple(dataset.joint_names); names=_names(joints)
    blocks={k:np.full((w,len(v)),np.nan) for k,v in names.items()}
    b=None if bbox_windows is None else np.asarray(bbox_windows,float)
    if b is not None and b.shape!=(w,n,4):raise ValueError(f"bbox_windows must have shape {(w,n,4)}")
    if b is not None:b=np.where(np.isfinite(b).all(axis=-1,keepdims=True),b,np.nan)
    def ji(side,part):
        for k,name in enumerate(joints):
            s=name.lower().replace("_","")
            if side in s and part in s:return k
        return None
    la,ra,lk,rk=ji("l","ankle"),ji("r","ankle"),ji("l","knee"),ji("r","knee")
    if None in (la,ra,lk,rk):la,ra,lk,rk=2,3,0,1
    lh,rh,lt,rt=ji("l","heel"),ji("r","heel"),ji("l","toe"),ji("r","toe")
    order=np.lexsort((np.asarray(dataset.win_start),np.asarray(dataset.trial_name).astype(str)))
    pl=np.full((w,j),np.nan);pf=pl.copy();pt=pl.copy(); speed=np.full(w,np.nan); knee_speed=speed.copy(); dist_range=speed.copy(); still=speed.copy(); moving=np.zeros(w)
    heel_speed=np.full(w,np.nan);pitch_speed=heel_speed.copy();heel_pl=np.full((w,2),np.nan);heel_pf=heel_pl.copy();pitch_pl=heel_pl.copy();pitch_pf=heel_pl.copy(); prior_map={}; trial_hist=defaultdict(list); subject_hist=defaultdict(list)
    for i in order:
        vm=valid[i]; pos=xy[i]; complete=vm.all(axis=1); bad=~complete
        runs=np.split(bad,np.flatnonzero(np.diff(bad.astype(int))!=0)+1); longest=max((len(x) for x in runs if len(x) and x[0]),default=0)
        qrow=[vm.mean(),imp[i].mean(),np.nanmean(np.where(vm,conf[i],np.nan)),np.nanmin(np.where(vm,conf[i],np.nan)) if vm.any() else np.nan,complete.mean(),longest/n,float(bool(dataset.usable_flag[i]))]
        for k in range(j):qrow += [vm[:,k].mean(),imp[i,:,k].mean(),np.nanmean(np.where(vm[:,k],conf[i,:,k],np.nan))]
        if j==8:
            foot=[k for k in (lh,rh,lt,rt) if k is not None]; qrow += [vm[:,foot].mean(),imp[i][:,foot].mean(),np.nanmean(np.where(vm[:,foot],conf[i][:,foot],np.nan)),vm[:,foot].all(axis=1).mean()]
        blocks["Q_only"][i]=qrow
        vel=np.full((n,j,2),np.nan); pair=vm[1:]&vm[:-1]
        transition=getattr(dataset,"transition_mask",None)
        if transition is not None:pair &= ~(transition[i,1:,None] | transition[i,:-1,None])
        d=np.diff(pos,axis=0)*fps; vel[1:][pair]=d[pair]; sp=np.linalg.norm(vel,axis=-1)
        for k in range(j):pl[i,k],pf[i,k],pt[i,k]=_spectrum(vel[:,k,1],fps)
        ank=np.concatenate([sp[:,la],sp[:,ra]]); speed[i]=np.nanmean(ank) if np.isfinite(ank).any() else np.nan
        dist=np.linalg.norm(pos[:,la]-pos[:,ra],axis=-1); ok=np.isfinite(dist); dist_range[i]=np.quantile(dist[ok],.9)-np.quantile(dist[ok],.1) if ok.any() else np.nan
        dx=pos[:,la,0]-pos[:,ra,0]; cross_ok=np.isfinite(dx[1:])&np.isfinite(dx[:-1]); cross_rate=np.mean(dx[1:][cross_ok]*dx[:-1][cross_ok]<0) if cross_ok.any() else np.nan
        shin=np.linalg.norm(pos[:,lk]-pos[:,la],axis=-1); shin=shin[vm[:,lk]&vm[:,la]]
        foreshortening=np.nanmean(dist)/(np.mean(shin)+1e-4) if shin.size and ok.any() else np.nan
        blocks["FE4"][i,6:9]=[cross_rate,_slope(dx),foreshortening]
        knee_speed[i]=np.nanmean(np.concatenate([sp[:,lk],sp[:,rk]])) if np.isfinite(sp[:,(lk,rk)]).any() else np.nan
        still[i]=np.mean(ank[np.isfinite(ank)]<.01) if np.isfinite(ank).any() else np.nan;moving[i]=float(np.isfinite(speed[i]) and speed[i]>=.02)
        # Q is detection-only; all movement/spectral rows ignore labels.
        if j==8 and None not in (lh,rh,lt,rt):
            heels=[sp[:,lh],sp[:,rh]]; toes=[sp[:,lt],sp[:,rt]]; pitches=[];pvs=[]
            for h,t in ((lh,lt),(rh,rt)):
                ok=vm[:,h]&vm[:,t]; pitch=np.full(n,np.nan);pitch[ok]=np.arctan2(pos[ok,h,1]-pos[ok,t,1],np.abs(pos[ok,h,0]-pos[ok,t,0])+1e-4)
                pv=np.full(n,np.nan);pp=ok[1:]&ok[:-1]
                if transition is not None:pp &= ~(transition[i,1:] | transition[i,:-1])
                pv[1:][pp]=np.diff(pitch)[pp]*fps;pitches.append(pitch);pvs.append(pv)
            hm=[np.nanmean(x) for x in heels]; tm=[np.nanmean(x) for x in toes]; heel_speed[i]=np.nanmean(hm);pitch_speed[i]=np.nanmean([np.nanmean(np.abs(x)) for x in pvs])
            row=[]
            for hidx,h in zip((lh,rh),heels):
                accel=np.linalg.norm(np.diff(vel[:,hidx,:],axis=0)*fps,axis=-1)
                row += list(_stats(h)[:3])+list(_stats(accel)[:3])
            row += [heel_speed[i]/(np.nanmean(tm)+1e-3)]
            for side,(pitch,pv,hidx) in enumerate(zip(pitches,pvs,(lh,rh))):
                plh,pfh,_=_spectrum(vel[:,hidx,1],fps)
                heel_pl[i,side]=plh;heel_pf[i,side]=pfh
                plp,pfp,_=_spectrum(pv,fps)
                pitch_pl[i,side]=plp;pitch_pf[i,side]=pfp
                row += [np.nanmean(pitch),np.nanmean(np.abs(pv)),np.nanstd(pv),np.nan,pfh,np.nan,pfp]
            row += tm+[abs(hm[0]-hm[1]),abs(np.nanmean(pvs[0])-np.nanmean(pvs[1])),hm[0]/(hm[1]+1e-3)]
            blocks["FE3"][i]=row
        if b is not None:
            bb=b[i]; okb=np.isfinite(bb).all(axis=1);cx=(bb[:,0]+bb[:,2])/2;cy=(bb[:,1]+bb[:,3])/2;ww=bb[:,2]-bb[:,0];hh=bb[:,3]-bb[:,1]; ar=np.divide(ww,hh,out=np.full(n,np.nan),where=np.isfinite(hh)&(hh>0)); area=ww*hh
            valid_heights=hh[np.isfinite(hh)&(hh>0)];scale=float(valid_heights.mean()) if valid_heights.size else np.nan
            vc=np.full(n,np.nan);vy=vc.copy();p=okb[1:]&okb[:-1];vc[1:][p]=np.diff(cx)[p]*fps;vy[1:][p]=np.diff(cy)[p]*fps
            vc=vc/scale if np.isfinite(scale) and scale>0 else vc;vy=vy/scale if np.isfinite(scale) and scale>0 else vy
            armean,arstd,_,_=_stats(ar)
            blocks["FE4"][i,[0,1,2,3,4,5,9,10,11,12,13,14,15]]=[_stats(np.abs(vc))[0],_stats(np.abs(vc))[2],_stats(np.abs(vy))[0],armean,arstd,_slope(ar),_slope(cx)/scale if np.isfinite(scale) and scale>0 else np.nan,_slope(cy)/scale if np.isfinite(scale) and scale>0 else np.nan,_stats(ww/scale)[0] if np.isfinite(scale) and scale>0 else np.nan,_stats(hh/scale)[0] if np.isfinite(scale) and scale>0 else np.nan,_stats(area/scale**2)[0] if np.isfinite(scale) and scale>0 else np.nan,_slope(area/scale**2) if np.isfinite(scale) and scale>0 else np.nan,okb.mean()]
        vy=(vel[:,la,1]+vel[:,ra,1])/2; acv,pv=_ac(vy); dxx=pos[:,la,0]-pos[:,ra,0];acd,pd=_ac(dxx); lag=int(round(pv*fps/2)) if np.isfinite(pv) else 0
        anti=_corr(vel[:-lag,la,1],vel[lag:,ra,1])-_corr(vel[:,la,1],vel[:,ra,1]) if lag else np.nan
        blocks["FE5"][i]=[acv,pv,acd,pd,anti,_ac(vel[:,la,1])[0],_ac(vel[:,ra,1])[0],_corr(vel[:,la,1],vel[:,ra,1]),_corr(dxx,np.arange(n)),abs(np.nanmean(sp[:,la])-np.nanmean(sp[:,ra])),abs(pv-pd) if np.isfinite(pv+pd) else np.nan,(np.isfinite(vel[:,la,1]).mean()+np.isfinite(vel[:,ra,1]).mean())/2]
        trial_hist[str(dataset.trial_name[i])].append(int(i))
    # FE2 history sorted by start and trial; its FI slot is filled only after fold calibration.
    for i in range(w):
        prior=sorted([p for p in trial_hist[str(dataset.trial_name[i])] if dataset.win_start[p]<dataset.win_start[i]],key=lambda p:dataset.win_start[p])[-3:];prior_map[i]=prior
        def mean_prev(a):
            vals=a[prior];return np.nanmean(vals) if len(vals) and np.isfinite(vals).any() else np.nan
        ratio=lambda a,b:a/(b+1e-4) if np.isfinite(a+b) else 1.
        speed_prev=mean_prev(speed);range_prev=mean_prev(dist_range)
        past_speed=[speed[p] for p in prior if np.isfinite(speed[p])]
        ema=past_speed[0] if past_speed else np.nan
        for value in past_speed[1:]:ema=.5*value+.5*ema
        elapsed=(dataset.win_start[i]-dataset.win_start[prior[-1]])/fps if prior else np.nan
        ema_slope=.5*(speed[i]-ema)/elapsed if np.isfinite(speed[i]+ema+elapsed) and elapsed>0 else 0.
        row=[ratio(speed[i],speed_prev),ratio(dist_range[i],range_prev),np.nan,ema_slope,float(bool(prior and moving[prior[-1]])),len(prior)/3]
        for lag in (1,2,3):
            p=prior[-lag] if len(prior)>=lag else None;row += [speed[p],dist_range[p],np.nan,float(moving[p])] if p is not None else [1.,1.,0.,0.]
        if j==8:row += [ratio(heel_speed[i],mean_prev(heel_speed)),ratio(pitch_speed[i],mean_prev(pitch_speed)),heel_speed[i]-mean_prev(heel_speed) if prior and np.isfinite(heel_speed[i]+mean_prev(heel_speed)) else 0.,float(heel_speed[i]>.02 and speed[i]<.01) if np.isfinite(heel_speed[i]+speed[i]) else 0.]
        blocks["FE2"][i]=row
    # FE6 expanding causal patient history: prior rows only, minimum five observations.
    for i in order:
        key=(int(dataset.subject_id[i]),str(dataset.trial_name[i]))
        prev=[p for p in subject_hist[key] if moving[p]>0]
        vals=[np.array([a[p] for p in prev]) for a in (speed,knee_speed,dist_range)]; qs=[]
        for a in vals:
            a=a[np.isfinite(a)];qs.append(float(np.quantile(a,.85)) if len(a)>=5 else np.nan)
        rel=[a/(q+_EPS) if np.isfinite(a+q) else np.nan for a,q in zip((speed[i],knee_speed[i],dist_range[i]),qs)]
        row=rel+qs+[float(sum(moving[p]>0 for p in prev)),float(sum(moving[p]>0 for p in prev)>=5),np.log1p(rel[0]) if np.isfinite(rel[0]) else np.nan,np.log1p(rel[1]) if np.isfinite(rel[1]) else np.nan]
        if j==8:
            hvals=np.array([heel_speed[p] for p in prev]);hvals=hvals[np.isfinite(hvals)];hq=float(np.quantile(hvals,.85)) if len(hvals)>=5 else np.nan
            row += [heel_speed[i]/(hq+_EPS) if np.isfinite(heel_speed[i]+hq) else np.nan,hq]
        blocks["FE6"][i]=row;subject_hist[key].append(int(i))
    names["FE1"]=[f"{v}_{joint}" for v in ("freeze_index_gated","log_p_loco","log_p_fog","total_kinetic_log_energy") for joint in joints]+["still_frame_frac","knee_to_ankle_fog_ratio","fi_gated_mean","log_loco_total","log_fog_total","total_kinetic_log_energy_total"]
    md={"names":names,"p_loco":pl,"p_fog":pf,"p_total":pt,"heel_p_loco":heel_pl,"heel_p_fog":heel_pf,"pitch_p_loco":pitch_pl,"pitch_p_fog":pitch_pf,"fe3_base":blocks["FE3"].copy(),"fe4_bbox_scale":"within-window mean bbox height; bbox speeds/slopes and width/height/area are height-normalized","still_frame_frac":still,"knee_p_fog":np.where(np.isfinite(pf[:,[lk,rk]]).any(axis=1),np.nansum(pf[:,[lk,rk]],axis=1),np.nan),"ankle_p_fog":np.where(np.isfinite(pf[:,[la,ra]]).any(axis=1),np.nansum(pf[:,[la,ra]],axis=1),np.nan),"joint_names":joints,"prior_window_indices":prior_map,"fe2_base":blocks["FE2"].copy(),"quiet_threshold":.01,"moving_threshold":.02,"spectral_bands_hz":{"loco":[.5,3.],"fog":[3.,8.]},"input_causality_note":"Input xy_clean_norm may use future gap interpolation and trial-wide bbox scaling."}
    return blocks,md

def fit_fe1(metadata,train_mask):
    """Fit P25 locomotor energy floor on training rows only."""
    p=np.asarray(metadata["p_loco"],float);mask=np.asarray(train_mask,bool)
    if mask.shape!=(len(p),):raise ValueError("train_mask must have shape (W,)")
    vals=p[mask];vals=vals[np.isfinite(vals)]
    return {"p_loco_floor":float(np.quantile(vals,.25)) if vals.size else 0.,"train_count":int(mask.sum()),"percentile":25.}

def transform_fe1(metadata,state):
    """Return FE1 matrix in metadata['names']['FE1'] order."""
    lo=np.asarray(metadata["p_loco"],float);fo=np.asarray(metadata["p_fog"],float);tot=np.asarray(metadata["p_total"],float);j=lo.shape[1];floor=max(float(state["p_loco_floor"]),_EPS)
    with np.errstate(invalid="ignore",divide="ignore"):
        return np.column_stack([fo/(lo+floor),np.log10(lo+1e-6),np.log10(fo+1e-6),np.log10(tot+1e-6),metadata["still_frame_frac"],metadata["knee_p_fog"]/(metadata["ankle_p_fog"]+floor),np.nanmean(fo/(lo+floor),axis=1),np.log10(_rowsum(lo)+1e-6),np.log10(_rowsum(fo)+1e-6),np.log10(_rowsum(tot)+1e-6)])

def transform_fe2(metadata,state):
    """Return FE2 with FI_gated_surge using the FE1 training-fold floor."""
    out=np.asarray(metadata["fe2_base"],float).copy();floor=max(float(state["p_loco_floor"]),_EPS);lo=np.asarray(metadata["p_loco"]);fo=np.asarray(metadata["p_fog"])
    gated=_rowsum(fo)/(_rowsum(lo)+floor)
    for i,prev in metadata["prior_window_indices"].items():
        out[i,2]=gated[i]-np.nanmean(gated[prev]) if prev and np.isfinite(gated[i]) and np.isfinite(gated[prev]).any() else 0.
        for lag in (1,2,3):
            if len(prev)>=lag:
                out[i,6+(lag-1)*4+2]=gated[prev[-lag]]
    return out

def transform_fe3(metadata,state):
    """Apply the training-fold energy floor to heel and foot-pitch spectra."""
    out=np.asarray(metadata["fe3_base"],float).copy();floor=max(float(state["p_loco_floor"]),_EPS)
    names=metadata["names"]["FE3"]
    with np.errstate(invalid="ignore",divide="ignore"):
        for side,label in enumerate(("left","right")):
            out[:,names.index(f"{label}_heel_vy_fi_gated")]=metadata["heel_p_fog"][:,side]/(metadata["heel_p_loco"][:,side]+floor)
            out[:,names.index(f"{label}_pitch_vel_fi_gated")]=metadata["pitch_p_fog"][:,side]/(metadata["pitch_p_loco"][:,side]+floor)
    return out
