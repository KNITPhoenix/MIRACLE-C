import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STYLES = {"MIRACLE_C":         ("#0B6E75", "D", "MIRACLE-C"),
        "MIRACLE_original_DS": ("#D9782D", "o", "Original MIRACLE-DS"),
        "MIRACLE_beta_DS":     ("#8554A1", "s", "Beta-calibrated MIRACLE-DS"),
        "LR":                  ("#3267B1", "^", "Logistic regression"),
        "GBC":                 ("#599B42", "v", "Gradient boosting"),
        "RFC":                 ("#7B7F86", "P", "Random forest")}
GROUP_ORDERS = {'age_group':       ['<65', '≥65'],
                'recorded_gender': ['Female', 'Male'],
                'fev1_group':      ['<80% predicted', '≥80% predicted'],
                'dlco_group':      ['<60% predicted', '≥60% predicted'],
                'procedure_group': ['Lobectomy', 'Sublobar (wedge/segmentectomy)']}
GROUP_NAMES = {'age_group':    'Age',
            'recorded_gender': 'Recorded gender',
            'fev1_group':      'FEV1',
            'dlco_group':      'DLCO',
            'procedure_group': 'Procedure'}

def ordered_rows(df, groups):
    rows = list()
    for group in groups:
        all_rows = df[df.subgroup == group]
        present_levels = list(dict.fromkeys(all_rows.level.astype(str)))
        wanted = [x for x in GROUP_ORDERS.get(group, []) if x in present_levels]
        wanted += [x for x in present_levels if x not in wanted]
        for level in wanted:
            r = all_rows[all_rows.level.astype(str) == level]
            if not r.empty:
                rows.append(dict(subgroup=group, level=level, n=int(r.iloc[0].n), events=int(r.iloc[0].events)))
    return rows

def make_comparison_auc_forest(df, model_names, dest, groups=None, title='Subgroup discrimination by model', xlim=(0.35, 1.0)):
    if groups is None:
        groups = list(GROUP_ORDERS)
    model_names = list(model_names)
    if not model_names:
        raise ValueError('Need at least one model')
    missing = set(model_names) - set(df.model.unique())
    if missing:
        raise ValueError(f'Missing model names in subgroup_metrics.csv: {missing}')
    sub = df.loc[(df.metric == 'auc') & (df.model.isin(model_names)) &
                 (df.ci_status == 'ok') & (df.subgroup.isin(groups))].copy()
    sub = sub.dropna(subset=['estimate', 'ci_lower', 'ci_upper'])
    if sub.empty:
        raise ValueError('No estimable AUROC estimates for selected groups/models')
    rows = ordered_rows(sub, groups)
    n = len(rows)
    if n == 0:
        raise ValueError('No matching subgroup levels')

    fig, ax = plt.subplots(figsize=(12.8, max(5.2, n*0.63 + 1.0)))
    offsets = np.linspace(-.27, .27, len(model_names)) if len(model_names)>1 else [0]
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, alpha=.15, linewidth=.8)
    ax.yaxis.grid(False)

    for i, row in enumerate(rows):
        if i % 2 == 0:
            ax.axhspan(i-.49, i+.49, color='#F5F7F9', zorder=0)
        key = (row['subgroup'],row['level'])
        for j, name in enumerate(model_names):
            r = sub[(sub.subgroup==key[0]) & (sub.level==key[1]) & (sub.model==name)]
            if r.empty:
                continue
            r = r.iloc[0]
            est,lo,hi = map(float,(r.estimate,r.ci_lower,r.ci_upper))
            color,marker,_ = STYLES.get(name, ('#444444','o',name))
            ax.errorbar(est, i + offsets[j],
                        xerr=np.array([[max(0, est-lo)], [max(0, hi-est)]]),
                        fmt=marker, color=color, ecolor=color, capsize=2.1,
                        elinewidth=1.4, markersize=5.4, markeredgewidth=.55,
                        markeredgecolor='white', zorder=4)

    for i in range(1, n):
        if rows[i-1]['subgroup'] != rows[i]['subgroup']:
            ax.axhline(i-.5, color='#A6ADB4', linewidth=.85, alpha=.65)
    labels = [f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}: {r['level']}\n"
              f"(n={r['n']}, PPC={r['events']})" for r in rows]
    labels = list()
    for r in rows:
        if GROUP_NAMES.get(r['subgroup'], r['subgroup']) == 'Procedure':
            if r['level'] == 'Sublobar (wedge/segmentectomy)':
                labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}:\n Sublobar (wedge/\nsegmentectomy)\n"
                                f"(n={r['n']}, PPC={r['events']})")
            else:
                labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}:\n {r['level']}\n"
                                f"(n={r['n']}, PPC={r['events']})")
        elif GROUP_NAMES.get(r['subgroup'], r['subgroup']) == 'Recorded gender':
            labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}:\n {r['level']}\n"
              f"(n={r['n']}, PPC={r['events']})")
        elif GROUP_NAMES.get(r['subgroup'], r['subgroup']) == 'FEV1' or GROUP_NAMES.get(r['subgroup'], r['subgroup']) == 'DLCO':
            labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}:\n {r['level']}\n"
              f"(n={r['n']}, PPC={r['events']})")
        else:
            labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}: {r['level']}\n"
              f"(n={r['n']}, PPC={r['events']})")
    ax.set_yticks(np.arange(n), labels)
    ax.invert_yaxis()
    ax.set_ylim(n-.55, -.55)
    ax.set_xlim(*xlim)
    ax.set_xlabel('AUROC (95% bootstrap confidence interval)', fontsize=11)
    ax.set_title(title, fontsize=13, loc='left', pad=12)
    ax.tick_params(axis='y', length=0, labelsize=9.2, pad=8)
    ax.tick_params(axis='x', labelsize=10)
    ax.spines[['top','right','left']].set_visible(False)
    handles = [Line2D([0], [0], marker=STYLES.get(m, ('#444444','o',m))[1],
                      color=STYLES.get(m, ('#444444','o',m))[0],
                      linestyle='-', linewidth=1.6, markersize=6,
                      label=STYLES.get(m, ('#444444','o',m))[2]) for m in model_names]
    ax.legend(handles=handles, loc='upper right', #  title='Model',
              bbox_to_anchor=(0.45, 0.9), frameon=False,
              fontsize=9.2, title_fontsize=9.5)
    ax.text(0,-.1,'Estimates are exploratory. CIs reflect sampling variation, not training variability.', transform=ax.transAxes, fontsize=9, color='#555E66')
    fig.subplots_adjust(left=.335, right=.76, top=.92, bottom=.15)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest.with_suffix('.png'), dpi=250, facecolor='white')
    fig.savefig(dest.with_suffix('.svg'), facecolor='white')
    plt.close(fig)

def make_delta_auc_forest(df, references, dest, groups=None, xlim=None):
    if groups is None:
        groups = list(GROUP_ORDERS)
    sub = df.loc[(df.metric=='auc') & (df.model=='MIRACLE_C') &
                 (df.reference.isin(references)) & (df.ci_status=='ok') &
                 (df.subgroup.isin(groups))].copy()
    if sub.empty:
        return
    rows = ordered_rows(sub, groups)
    n = len(rows)
    fig,ax=plt.subplots(figsize=(12.8,max(5.2,n*.63+1.0)))
    offsets=np.linspace(-.12,.12,len(references))
    ax.axvline(0, ls='--', lw=1.2, color='#737B85')
    ax.set_axisbelow(True);ax.xaxis.grid(True, alpha=.15)
    for i,row in enumerate(rows):
        if i%2==0:ax.axhspan(i-.49,i+.49,color='#F5F7F9',zorder=0)
        for j,reference in enumerate(references):
            r=sub[(sub.subgroup==row['subgroup']) & (sub.level==row['level']) &
                  (sub.reference==reference)]
            if r.empty:continue
            r=r.iloc[0]
            est,lo,hi=map(float,(r.estimate,r.ci_lower,r.ci_upper))
            color,marker,_=STYLES.get(reference,('#444444','o',reference))
            ax.errorbar(est,i+offsets[j],xerr=np.array([[max(0,est-lo)],[max(0,hi-est)]]),
                        fmt=marker,color=color,ecolor=color,capsize=2,elinewidth=1.4,
                        markersize=5.5,markeredgecolor='white',zorder=4)
    for i in range(1,n):
        if rows[i-1]['subgroup']!=rows[i]['subgroup']:ax.axhline(i-.5,color='#A6ADB4',lw=.85)
    labels = list()
    for r in rows:
        if GROUP_NAMES.get(r['subgroup'], r['subgroup']) == 'Procedure':
            if r['level'] == 'Sublobar (wedge/segmentectomy)':
                labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}:\n Sublobar (wedge/\nsegmentectomy)\n"
                                f"(n={r['n']}, PPC={r['events']})")
            else:
                labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}:\n {r['level']}\n"
                                f"(n={r['n']}, PPC={r['events']})")
        elif GROUP_NAMES.get(r['subgroup'], r['subgroup']) == 'Recorded gender':
            labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}:\n {r['level']}\n"
              f"(n={r['n']}, PPC={r['events']})")
        elif GROUP_NAMES.get(r['subgroup'], r['subgroup']) == 'FEV1' or GROUP_NAMES.get(r['subgroup'], r['subgroup']) == 'DLCO':
            labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}:\n {r['level']}\n"
              f"(n={r['n']}, PPC={r['events']})")
        else:
            labels.append(f"{GROUP_NAMES.get(r['subgroup'], r['subgroup'])}: {r['level']}\n"
              f"(n={r['n']}, PPC={r['events']})")
    ax.set_yticks(np.arange(n), labels)
    ax.invert_yaxis();ax.set_ylim(n-.55,-.55)
    if xlim:ax.set_xlim(*xlim)
    ax.set_xlabel('Paired ΔAUROC (MIRACLE-C − comparator), 95% bootstrap CI')
    ax.set_title('Exploratory within-subgroup differences in discrimination', loc='left', fontsize=13, pad=12)
    ax.tick_params(axis='y',length=0,labelsize=9.2,pad=8)
    ax.spines[['top','right','left']].set_visible(False)
    handles=[Line2D([0],[0],marker=STYLES.get(r,('#444444','o',r))[1],
              color=STYLES.get(r,('#444444','o',r))[0], lw=1.6, markersize=6,
              label=f"vs {STYLES.get(r,('#444444','o',r))[2]}") for r in references]
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(0.55,0.9),frameon=False) # ,title='Comparator'
    fig.subplots_adjust(left=.335,right=.76,top=.92,bottom=.13)
    dest=Path(dest);dest.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest.with_suffix('.png'),dpi=250,facecolor='white')
    fig.savefig(dest.with_suffix('.svg'),facecolor='white')
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--metrics',required=True)
    parser.add_argument('--paired',default=None)
    parser.add_argument('--outdir',default='subgroup_figures')
    args=parser.parse_args()
    df=pd.read_csv(args.metrics)
    outdir=Path(args.outdir)
    groups=list(GROUP_ORDERS)
    make_comparison_auc_forest(df, ['MIRACLE_C','MIRACLE_original_DS','LR'], outdir/'subgroup_auc_main_3models',groups)
    make_comparison_auc_forest(df, ['MIRACLE_C','MIRACLE_original_DS','MIRACLE_beta_DS','LR','GBC'],
                            outdir/'subgroup_auc_all_5models',groups, title='Exploratory subgroup discrimination — full comparator view')
    make_comparison_auc_forest(df,['MIRACLE_C'],outdir/'subgroup_auc_miracle_c_only',groups, title='MIRACLE-C discrimination across clinical subgroups')
    if args.paired:
        make_delta_auc_forest(pd.read_csv(args.paired), ['MIRACLE_original_DS','LR'],outdir/'paired_delta_auc_main',groups)
    print('Saved figures in',outdir.resolve())

if __name__=='__main__': 
    main()