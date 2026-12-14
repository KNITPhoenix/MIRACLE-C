import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import expit
from sklearn.metrics import roc_auc_score, roc_curve
import statsmodels.api as sm
from categorical_decode_grouping_script import derive_groups, ALL_FIELDS

EPS = 1e-7

def grouped_ece(y, p, w, n_bins=5):
    indices = np.argsort(p)
    total = w.sum()
    value = 0.0
    for ix in np.array_split(indices, n_bins):
        if ix.size == 0:
            continue
        ww = w[ix]
        value += (ww.sum()/total) * abs(np.average(y[ix], weights=ww) - np.average(p[ix], weights=ww))
    return float(value)

def tpr_at_fpr(y, p, fpr_limit):
    fpr, tpr, _ = roc_curve(y, p)
    eligible = fpr <= fpr_limit
    return float(np.max(tpr[eligible])) if eligible.any() else 0.0

def calibration_regression(y, p, w):
    lp = np.log(np.clip(p, EPS, 1-EPS) / (1 - np.clip(p, EPS, 1-EPS)))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            citl = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(),
                          offset=lp, freq_weights=w).fit(maxiter=100).params[0]
            joint = sm.GLM(y, sm.add_constant(lp, has_constant='add'),
                           family=sm.families.Binomial(), freq_weights=w).fit(maxiter=100).params
            vals = [float(citl), float(joint[0]), float(joint[1])]
            return vals if np.all(np.isfinite(vals)) else [np.nan]*3
        except Exception:
            return [np.nan]*3

def basic_metrics(y, p, w, fprs, thresholds, bins, calc_cal=False, cutoffs=None, include_descriptive_fpr=True):
    if len(y) == 0 or w.sum() <= 0 or len(np.unique(y)) < 2:
        return {}
    pi_g = float(np.average(y, weights=w))
    pp = np.clip(p, EPS, 1-EPS)
    out = {'auc': float(roc_auc_score(y, p)),
        'brier': float(np.average((p-y)**2, weights=w)),
        'ece': grouped_ece(y, p, w, bins),
        'log_loss': float(np.average(-(y*np.log(pp)+(1-y)*np.log1p(-pp)), weights=w)),
        'weighted_mean_prediction': float(np.average(p, weights=w)),
        'calibration_risk_difference': float(np.average(y-p, weights=w))}
    if include_descriptive_fpr:
        for v in fprs:
            out[f'tpr_at_subgroup_fpr_{v:.2f}'] = tpr_at_fpr(y, p, v)
    for t in thresholds:
        pos_pred = p >= t
        tp = float(w[(y==1)&pos_pred].sum()/w.sum())
        fp = float(w[(y==0)&pos_pred].sum()/w.sum())
        nb = tp - fp*t/(1-t)
        all_nb = pi_g - (1-pi_g)*t/(1-t)
        suffix = f'{t:.2f}'
        out[f'net_benefit_{suffix}'] = nb
        out[f'nb_minus_treat_all_{suffix}'] = nb-all_nb
        out[f'net_avoided_per_100_{suffix}'] = 100*(nb-all_nb)*(1-t)/t
    if cutoffs:
        for label, c in cutoffs.items():
            pred = p >= float(c)
            out[f'sensitivity_fixed_cutoff_{label}'] = float(np.mean(pred[y==1]))
            out[f'specificity_fixed_cutoff_{label}'] = float(np.mean(~pred[y==0]))
    if calc_cal:
        a,b,c = calibration_regression(y, p, w)
        out['calibration_in_large_offset'] = a
        out['calibration_intercept_joint'] = b
        out['calibration_slope_joint'] = c
    return out

def group_column(series, definition):
    kind = definition['kind']
    if kind == 'category':
        out = series.astype('string').str.strip()
        out = out.replace({'': pd.NA})
        remap = definition.get('mapping', {})
        if remap:
            out = out.replace(remap)
        return out.fillna('Missing').astype(str)
    if kind == 'numeric':
        v = pd.to_numeric(series, errors='coerce')
        edges = definition['edges']
        labels = definition['labels']
        if len(edges) != len(labels)+1:
            raise ValueError(f'Numeric group: edges must have one more value than labels: {definition}')
        out = pd.cut(v, bins=edges, labels=labels, right=False, include_lowest=True)
        # Out-of-range numeric values are missing; review the edges before analysis.
        return out.astype('string').fillna('Missing').astype(str)
    raise ValueError(f'Unknown grouping kind: {kind}')

def load_data(cfg):
    idc=cfg.get('id_column','patient_id'); yc=cfg.get('label_column','y_true')
    pred=pd.read_csv(cfg['predictions_csv'],dtype={idc:str})
    clinical=pd.read_csv(cfg['clinical_csv'],dtype={idc:str})
    for label, frame in [('Predictions',pred),('Clinical',clinical)]:
        if idc not in frame.columns or frame[idc].isna().any():
            raise ValueError(f'{label}: missing/NULL ID column {idc}')
        if frame[idc].duplicated().any():
            raise ValueError(f'{label}: duplicate patient IDs (require one record per patient)')
    if yc not in pred.columns:
        raise ValueError(f'Prediction CSV missing binary outcome {yc!r}')
    if not pred[yc].isin([0,1]).all() or pred[yc].nunique()!=2:
        raise ValueError('Outcome must contain both 0 and 1')
    # Earlier JSON-combination tools sometimes created positional IDs ('0'...'199').
    # They are not actual patient identifiers and cannot be joined to clinical records
    # unless the row-to-patient map has been independently verified.
    if set(pred[idc].astype(str))==set(str(i) for i in range(len(pred))):
        if not cfg.get('verified_positional_ids',False):
            raise ValueError('Prediction IDs appear positional (0..n-1), not real pseudonymous patient IDs. Recover patient-ID mapping from test dataset or verify patient row order, then set verified_positional_ids=true explicitly.')
    for model,column in cfg['models'].items():
        if column not in pred:raise KeyError(f'Model {model}: missing probability column {column!r}')
        p=pd.to_numeric(pred[column],errors='coerce').to_numpy(dtype=float)
        if not np.isfinite(p).all() or (p<0).any() or (p>1).any():
            raise ValueError(f'Model {model} has missing, invalid or out-of-range probabilities')
    absent=[c for c in ALL_FIELDS if c not in clinical]
    if absent:raise KeyError(f'Clinical CSV missing raw fields: {absent}')
    # Explicitly refuse shared names in predictions to prevent automatic _x/_y suffixes.
    overlap=(set(ALL_FIELDS)&set(pred.columns))
    if overlap:raise ValueError(f'Prediction CSV already contains raw clinical columns; remove duplicates before merge: {sorted(overlap)}')
    clinical=clinical[[idc,*ALL_FIELDS]]
    data=pred.merge(clinical,on=idc,how='left',validate='one_to_one',indicator=True)
    unmatched=data['_merge']!='both'
    if unmatched.any():
        raise ValueError(f'{int(unmatched.sum())} prediction patients lack clinical metadata; first IDs: {data.loc[unmatched,idc].head().tolist()}')
    data=data.drop(columns='_merge')
    derived=derive_groups(data)
    requested=cfg.get('group_columns',list(derived.columns))
    invalid=set(requested)-set(derived.columns)
    if invalid:raise ValueError(f'Unknown group_columns: {sorted(invalid)}; allowed: {list(derived.columns)}')
    for col in requested:data[col]=derived[col]
    return data

def summarize_ci(point, draws, conf=0.95, min_valid=0.8):
    z=np.asarray(draws, dtype=float)
    finite=z[np.isfinite(z)]
    if len(finite) < max(30,int(len(z)*min_valid)):
        return dict(estimate=point, ci_lower=np.nan, ci_upper=np.nan,
                    bootstrap_se=np.nan, valid_replicates=len(finite), ci_status='insufficient_valid_bootstraps')
    lo,hi=np.quantile(finite,[(1-conf)/2,1-(1-conf)/2])
    return dict(estimate=point, ci_lower=float(lo),ci_upper=float(hi), bootstrap_se=float(np.std(finite,ddof=1)),valid_replicates=len(finite),ci_status='ok')

def evaluation(cfg):
    data=load_data(cfg)
    ycol=cfg.get('label_column','y_true'); y=data[ycol].to_numpy(dtype=int)
    pi=float(cfg['target_prevalence']); q=float(y.mean())
    if not (0<pi<1 and 0<q<1): raise ValueError('Both target and sample prevalence must be (0,1)')
    w=np.where(y==1,pi/q,(1-pi)/(1-q))
    models={m:data[col].to_numpy(dtype=float) for m,col in cfg['models'].items()}
    focus=cfg.get('focus_model',list(models)[0]);
    if focus not in models: raise ValueError('focus_model not found')
    for comp in cfg.get('comparators',[]):
        if comp not in models: raise ValueError(f'Unknown comparator: {comp}')
    th=[float(x) for x in cfg.get('decision_thresholds',[.1,.2,.3])]
    if any(not 0<x<1 for x in th): raise ValueError('DCA thresholds must be strictly between 0 and 1')
    fprs=[float(x) for x in cfg.get('fixed_fprs',[.2,.3])]
    if any(not 0<=x<=1 for x in fprs): raise ValueError('fixed_fprs must be in [0,1]')
    cutoffs=cfg.get('validation_cutoffs',{})
    for model_name, cs in cutoffs.items():
        if model_name not in models: raise ValueError(f'Unknown model in validation_cutoffs: {model_name}')
        if not isinstance(cs, dict) or any(not 0<=float(v)<=1 for v in cs.values()):
            raise ValueError('Validation cutoffs must be a dict of probability thresholds in [0,1]')
    B=int(cfg.get('bootstrap_replicates',2000)); rng=np.random.default_rng(int(cfg.get('seed',2026)))
    ci=float(cfg.get('confidence',0.95))
    min_n=int(cfg.get('min_n',30)); min_each=int(cfg.get('min_each_class',10))
    cal_each=int(cfg.get('calibration_min_each_class',25))
    cal_min_n=int(cfg.get('calibration_min_n',70))
    cal_models=set(cfg.get('calibration_models',[focus]))
    for cm in cal_models:
        if cm not in models: raise ValueError(f'Unknown calibration_model: {cm}')
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    boot=[np.concatenate([rng.choice(pos,len(pos),replace=True),rng.choice(neg,len(neg),replace=True)]) for _ in range(B)]
    summary=[]; output=[]; paired=[]
    for g in cfg.get('group_columns', []):
        values=data[g].to_numpy()
        for level in sorted(pd.unique(values)):
            mask=values==level; ix=np.flatnonzero(mask); n=len(ix)
            npos=int(y[ix].sum()); nneg=n-npos
            weighted_share=float(w[ix].sum()/w.sum())
            subgroup_prev=float(np.average(y[ix],weights=w[ix])) if n else np.nan
            valid=n>=min_n and min(npos,nneg)>=min_each and level!='Missing'
            note=('ok' if valid else ('missing_group_not_evaluated' if level=='Missing' else 'too_small_for_reliable_estimation'))
            meta={'subgroup':g, 'level':str(level), 'n':n, 'events':npos,'non_events':nneg,
                  'sample_prevalence':npos/n if n else np.nan,
                  'estimated_population_prevalence':subgroup_prev,
                  'estimated_population_share':weighted_share,
                  'status':note}
            summary.append(meta)
            if not valid: continue
            point={}; draws={}
            for model_name,p in models.items():
                has_cal=model_name in cal_models and n>=cal_min_n and min(npos,nneg)>=cal_each
                point[model_name]=basic_metrics(y[ix],p[ix],w[ix],fprs,th,
                         cfg.get('ece_bins',5),calc_cal=has_cal,cutoffs=cutoffs.get(model_name))
                draws[model_name]={metric:np.full(B,np.nan) for metric in point[model_name]}
            for b,bs in enumerate(boot):
                gix=bs[mask[bs]]
                if len(gix)<2 or len(np.unique(y[gix]))<2: continue
                yp=y[gix]; wp=w[gix]
                for model_name,p in models.items():
                    has_cal=('calibration_slope_joint' in point[model_name] and
                             min(int(yp.sum()),int(len(yp)-yp.sum()))>=cal_each)
                    metrics=basic_metrics(yp,p[gix],wp,fprs,th,cfg.get('ece_bins',5),
                                          calc_cal=has_cal,cutoffs=cutoffs.get(model_name))
                    for metric in point[model_name]:
                        if metric in metrics: draws[model_name][metric][b]=metrics[metric]
            for model_name in models:
                for metric,value in point[model_name].items():
                    output.append({**meta,'model':model_name,'metric':metric,
                                   **summarize_ci(value,draws[model_name][metric],ci)})
            for comp in cfg.get('comparators',[]):
                common=set(point[focus]) & set(point[comp])
                for metric in sorted(common):
                    delta=point[focus][metric]-point[comp][metric]
                    diff=draws[focus][metric]-draws[comp][metric]
                    paired.append({**meta,'model':focus,'reference':comp,'metric':metric,
                                   **summarize_ci(delta,diff,ci)})
            print(f'{g}: {level} (n={n}, PPC={npos}) completed')
    result={'subgroup_counts':pd.DataFrame(summary), 'subgroup_metrics':pd.DataFrame(output),
            'subgroup_paired_differences':pd.DataFrame(paired)}
    # Provide compact, manuscript-ready summary of primary groups (numeric values remain in long CSV).
    main_groups=cfg.get('main_forest_groups',[])
    key_metrics=['auc','tpr_at_subgroup_fpr_0.20','tpr_at_subgroup_fpr_0.30',
                 'brier','ece','log_loss','net_benefit_0.20',
                 'calibration_in_large_offset','calibration_slope_joint']
    focus_rows=result['subgroup_metrics']
    focus_rows=focus_rows[(focus_rows.model==focus)&focus_rows.subgroup.isin(main_groups)&
                          focus_rows.metric.isin(key_metrics)].copy()
    if not focus_rows.empty:
        def fmt_metric(row):
            if row.ci_status!='ok' or not np.isfinite(row.ci_lower):
                return f'{row.estimate:.3f} (CI not estimable)'
            return f'{row.estimate:.3f} [{row.ci_lower:.3f}, {row.ci_upper:.3f}]'
        focus_rows['formatted']=focus_rows.apply(fmt_metric,axis=1)
        idx=['subgroup','level','n','events','non_events','estimated_population_prevalence']
        focus_rows=focus_rows.pivot_table(index=idx,columns='metric',values='formatted',aggfunc='first').reset_index()
        focus_rows.columns.name=None
    result['subgroup_main_table']=focus_rows
    dest=Path(cfg.get('output_dir','subgroup_results'));dest.mkdir(parents=True,exist_ok=True)
    for fname, table in result.items():table.to_csv(dest/f'{fname}.csv',index=False)
    meta={'test_n':len(y),'sample_prevalence':q,'target_prevalence':pi,
          'bootstrap_replicates':B, 'seed':cfg.get('seed',2026),
          'approach':'outcome-stratified patient bootstrap; same resamples across models and groups; original full sample weights',
          'subgroup_population_prevalence':'Estimated from outcome-class subgroup shares and fixed target prevalence',
          'interpretation':'Sampling uncertainty conditional on fixed model predictions and target prevalence; no multiplicity adjustment',
          'subgroup_tpr':'Group-specific empirical ROC operating point, NOT shared threshold',
          'validation_cutoffs':'Optional; supplied externally from development data, NEVER learned from test'}
    (dest/'analysis_metadata.json').write_text(json.dumps(meta,indent=2))
    try:
        make_forest_panels(result['subgroup_metrics'], focus, dest, cfg.get('main_forest_groups', []), overall_auc=float(roc_auc_score(y, models[focus])))
        make_comparison_auc_forest(result['subgroup_metrics'], cfg.get('forest_comparison_models', [focus]), dest, cfg.get('main_forest_groups', []))
    except ImportError: print('matplotlib missing; tables saved, forest plot skipped')
    return result

def make_forest_panels(df,focus,dest,groups,overall_auc):
    if df.empty:return
    metrics=[('auc','AUROC',overall_auc),('brier','Population-adjusted Brier score',None),
             ('net_benefit_0.20','Population-adjusted net benefit (threshold 20%)',None)]
    for key,xlabel,overall in metrics:
        plot=df[(df.model==focus)&(df.metric==key)&(df.ci_status=='ok')].copy()
        if groups:plot=plot[plot.subgroup.isin(groups)]
        if plot.empty:continue
        sort_order={v:i for i,v in enumerate(groups)} if groups else {}
        plot['group_order']=plot.subgroup.map(lambda x:sort_order.get(x,999))
        plot=plot.sort_values(['group_order','subgroup','level']).reset_index(drop=True)
        plot['label']=plot['subgroup'].str.replace('_',' ',regex=False)+': '+plot['level']+              '  (n='+plot['n'].astype(str)+', PPC='+plot['events'].astype(str)+')'
        yy=np.arange(len(plot))
        fig,ax=plt.subplots(figsize=(10,max(4,0.42*len(plot)+1.7)))
        est=plot.estimate.to_numpy(dtype=float);lo=plot.ci_lower.to_numpy(dtype=float);hi=plot.ci_upper.to_numpy(dtype=float)
        ax.errorbar(est,yy,xerr=np.vstack([np.maximum(0,est-lo),np.maximum(0,hi-est)]),
                    fmt='o',markersize=4,capsize=2,ecolor='0.45',color='0.2')
        if overall is not None:ax.axvline(overall,linestyle='--',color='0.6',label='Full-test AUROC')
        if key=='net_benefit_0.20':ax.axvline(0,linestyle=':',color='0.5')
        ax.set_yticks(yy,plot.label.to_list());ax.invert_yaxis()
        if key=='auc':ax.set_xlim(0,1)
        ax.set_xlabel(xlabel+' (95% percentile bootstrap CI)')
        ax.set_title(f'{focus}: exploratory subgroup reliability')
        if overall is not None:ax.legend(loc='lower right')
        fig.tight_layout()
        stem={'auc':'forest_auc','brier':'forest_brier','net_benefit_0.20':'forest_net_benefit_0p20'}[key]
        fig.savefig(dest/f'{stem}.png',dpi=220,bbox_inches='tight')
        fig.savefig(dest/f'{stem}.svg',bbox_inches='tight')
        plt.close(fig)

def make_comparison_auc_forest(df,model_names,dest,groups):
    if len(model_names)<2:return
    model_names=model_names#[:3]
    sub=df[(df.metric=='auc')&df.model.isin(model_names)&(df.ci_status=='ok')]
    if groups:sub=sub[sub.subgroup.isin(groups)]
    if sub.empty:return
    group_order={g:i for i,g in enumerate(groups)}
    group_pairs=(sub[['subgroup','level','n','events']].drop_duplicates()
       .assign(order=lambda d:d.subgroup.map(lambda v:group_order.get(v,999)))
       .sort_values(['order','subgroup','level']).reset_index(drop=True))
    names=(group_pairs.subgroup.str.replace('_',' ',regex=False)+': '+group_pairs.level+
        ' (n='+group_pairs.n.astype(str)+', PPC='+group_pairs.events.astype(str)+')').tolist()
    fig,ax=plt.subplots(figsize=(11,max(4,len(names)*.48+1.5)))
    offsets=np.linspace(-.18,.18,len(model_names))
    for j,name in enumerate(model_names):
        pts=sub[sub.model==name].set_index(['subgroup','level'])
        for i,rec in group_pairs.iterrows():
            key=(rec.subgroup,rec.level)
            if key not in pts.index:continue
            r=pts.loc[key]
            if isinstance(r,pd.DataFrame):r=r.iloc[0]
            ax.errorbar(float(r.estimate),i+offsets[j],
                xerr=np.array([[max(0,float(r.estimate-r.ci_lower))],
                               [max(0,float(r.ci_upper-r.estimate))]]),
                fmt='o',markersize=3.5,capsize=2, label=name if i==0 else None)
    ax.set_yticks(np.arange(len(names)),names);ax.invert_yaxis();ax.set_xlim(0,1)
    ax.set_xlabel('Subgroup AUROC (95% percentile bootstrap CI)')
    ax.set_title('Exploratory subgroup discrimination — model comparisons')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(dest/'forest_auc_comparators.png',dpi=220,bbox_inches='tight')
    fig.savefig(dest/'forest_auc_comparators.svg',bbox_inches='tight')
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    result=evaluation(cfg)
    for k,t in result.items():print(f'{k}: {len(t)} rows')

if __name__=='__main__':
    main()