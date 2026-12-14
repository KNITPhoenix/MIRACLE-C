import re
import numpy as np
import pandas as pd

CODEBOOK = {'Gender': {1: 'Female', 2: 'Male'}, 'Prior Cardiothoracic Surgery': {3: 'No', 4: 'Yes'}, 'Preoperative Chemo - Current Malignancy': {5: 'No', 6: 'Yes'}, 'Preoperative Thoracic Radiation Therapy': {7: 'No', 8: 'Yes'}, 'Cigarette Smoking': {9: 'Never smoked', 10: 'Past smoker (stopped more than 1 month prior to operation)', 11: 'Current smoker'}, 'ECOG Score': {12: '0 - Fully active, able to carry on all pre-disease performance without restriction', 13: '1 - Restricted in physically strenuous activity but ambulatory and able to carry out work of a light or sedentary nature, e.g., light house work, offi', 14: '2 - Ambulatory and capable of all self-care but unable to carry out any work activities. Up and about more than 50% of waking hours', 15: '3 - Capable of only limited self-care, confined to bed or chair more than 50% of waking hours', 16: '4 - Completely disabled; cannot carry on any selfcare; totally confined to bed or chair'}, 'ASA Classification': {17: 'I', 18: 'II', 19: 'III', 20: 'IV', 21: 'V'}, 'Tumor Size': {22: '<3cm', 23: '3-5cm', 24: '5-7cm', 25: '>7cm'}, 'Clinical Staging - Lung Cancer - T': {26: 'TO', 27: 'T1', 28: 'T2', 29: 'T3', 30: 'T4'}, 'Clinical Staging - Lung Cancer - N': {31: 'N0', 32: 'N1', 33: 'N2'}, 'Clinical Staging - Lung Cancer - M': {34: 'M0', 35: 'M1'}, 'Procedure': {36: 'lymphadenectomy', 37: 'wedge', 38: 'segmentectomy', 39: 'plication', 40: 'decortication', 41: 'unlisted', 42: 'lobectomy', 43: 'chest wall excision', 44: 'pneumonectomy'}}
CONTINUOUS = ['Age','BMI','FEV1 Predicted','DLCO Predicted','Pack-Years Of Cigarette Use']
ALL_FIELDS = ['Age','BMI','FEV1 Predicted','DLCO Predicted','Pack-Years Of Cigarette Use',
            'Gender','Prior Cardiothoracic Surgery','Preoperative Chemo - Current Malignancy',
            'Preoperative Thoracic Radiation Therapy','Cigarette Smoking','ECOG Score',
            'ASA Classification','Tumor Size','Clinical Staging - Lung Cancer - T',
            'Clinical Staging - Lung Cancer - N','Clinical Staging - Lung Cancer - M','Procedure']
MISSING_STRINGS={'', 'na', 'n/a', 'nan', 'null', 'none', 'missing', 'unknown', 'not available'}

def decode_one(value, field):
    if pd.isna(value): return 'Missing'
    text=str(value).strip()
    if text.casefold() in MISSING_STRINGS: return 'Missing'
    mapping=CODEBOOK[field]
    try:
        v=float(text)
        if v.is_integer() and int(v) in mapping: return mapping[int(v)]
        if np.isfinite(v):
            raise ValueError(f'{field}: numeric code {value!r} not in its allowed global codebook {list(mapping)}')
    except (ValueError, TypeError) as e:
        if isinstance(e, ValueError) and 'not in its allowed global codebook' in str(e): raise
    # Accept the original key-like codebook strings (Gender::Female)
    if '::' in text:
        prefix, text = text.split('::',1)
        if prefix.strip().casefold()!=field.casefold() and not (field=='Tumor Size' and prefix.strip().casefold()=='tumor Size'):
            raise ValueError(f'{field}: conflicting category prefix {prefix!r}')
        text=text.strip()
    for label in mapping.values():
        if text.casefold()==str(label).casefold(): return label
    # ECOG may be provided as the full clinical description beginning '0 - Fully active...'
    if field=='ECOG Score':
        m=re.match(r'^([0-4])(?:\s*[-–:]|$)', text)
        if m:return m.group(1)
    # Recognize common text variation only when unambiguous
    synonyms={
       'Cigarette Smoking':{'never':'Never smoked','former':'Past smoker (stopped more than 1 month prior to operation)',
                             'past':'Past smoker (stopped more than 1 month prior to operation)', 'current':'Current smoker'},
       'Procedure':{'wedge resection':'wedge'},
    }
    if text.casefold() in synonyms.get(field,{}):return synonyms[field][text.casefold()]
    raise ValueError(f'{field}: unrecognized category {value!r}; check codebook and source encoding')

def decode_column(df, field):
    if field not in df: raise KeyError(f'Metadata missing required column {field!r}')
    return df[field].map(lambda x:decode_one(x,field))

def continuous(df, field):
    if field not in df:raise KeyError(f'Metadata missing required column {field!r}')
    source=df[field]
    out=pd.to_numeric(source,errors='coerce')
    unexpected=source.notna() & out.isna() & (~source.astype(str).str.strip().str.lower().isin(MISSING_STRINGS))
    if unexpected.any(): raise ValueError(f'{field}: invalid numeric values: {source[unexpected].head().tolist()}')
    finite=out.dropna()
    if not np.isfinite(finite).all():raise ValueError(f'{field}: infinities or invalid numerical values')
    if field=='Age' and len(finite) and finite.median()<15:
        raise ValueError('Age appears normalized/scaled. Provide RAW years, not model input tensors')
    if field in ('FEV1 Predicted','DLCO Predicted') and len(finite) and finite.median()<=2:
        raise ValueError(f'{field} appears to be recorded as a fraction or standardized value. Supply percentages, e.g. 65 for 65%.')
    return out

def numeric_group(x,edges,labels):
    if (x.dropna()<0).any():raise ValueError('Negative continuous clinical value encountered; check missing-value coding')
    v=pd.cut(x,bins=edges,labels=labels,right=False,include_lowest=True)
    ungrouped=(x.notna() & v.isna())
    if ungrouped.any(): raise ValueError(f'Numeric value outside prespecified bounds, examples: {x[ungrouped].head().tolist()}')
    return v.astype('string').fillna('Missing').astype(str)

def derive_groups(meta):
    for field in ALL_FIELDS:
        if field not in meta: raise KeyError(f'Missing {field!r}; supply raw 17 features')
    c={k:decode_column(meta,k) for k in CODEBOOK}
    age=continuous(meta,'Age'); bmi=continuous(meta,'BMI')
    fev1=continuous(meta,'FEV1 Predicted');dlco=continuous(meta,'DLCO Predicted')
    pack=continuous(meta,'Pack-Years Of Cigarette Use')
    g=pd.DataFrame(index=meta.index)
    g['age_group']=numeric_group(age,[0,65,150],['<65','≥65'])
    g['recorded_gender']=c['Gender']
    g['bmi_group']=numeric_group(bmi,[0,25,30,200],['<25','25–<30','≥30'])
    g['fev1_group']=numeric_group(fev1,[0,80,500],['<80% predicted','≥80% predicted'])
    g['dlco_group']=numeric_group(dlco,[0,60,500],['<60% predicted','≥60% predicted'])
    g['packyears_group']=numeric_group(pack,[0,1e-9,30,1000],['0','>0–<30','≥30'])
    g['prior_cardiothoracic_surgery']=c['Prior Cardiothoracic Surgery']
    g['preoperative_chemo']=c['Preoperative Chemo - Current Malignancy']
    g['preoperative_thoracic_rt']=c['Preoperative Thoracic Radiation Therapy']
    g['smoking_group']=c['Cigarette Smoking'].replace({
      'Never smoked':'Never','Past smoker (stopped more than 1 month prior to operation)':'Former','Current smoker':'Current'})
    g['ecog_group']=c['ECOG Score'].map(lambda v:'Missing' if v=='Missing' else ('ECOG 0' if v=='0' else 'ECOG ≥1'))
    g['asa_group']=c['ASA Classification'].map(lambda v:'Missing' if v=='Missing' else ('ASA I–II' if v in ('I','II') else 'ASA III–V'))
    g['tumor_size_group']=c['Tumor Size'].replace({'<3cm':'<3 cm','3-5cm':'≥3 cm','5-7cm':'≥3 cm','>7cm':'≥3 cm'})
    g['clinical_t_group']=c['Clinical Staging - Lung Cancer - T'].map(lambda v:'Missing' if v=='Missing' else ('TO/T1/T2' if v in ('TO','T1','T2') else 'T3/T4'))
    g['clinical_n_group']=c['Clinical Staging - Lung Cancer - N'].map(lambda v:'Missing' if v=='Missing' else ('N0' if v=='N0' else 'N1/N2'))
    g['clinical_m_group']=c['Clinical Staging - Lung Cancer - M']
    def proc_group(v):
        if v=='Missing':return v
        if v in ('wedge','segmentectomy'):return 'Sublobar (wedge/segmentectomy)'
        if v=='lobectomy':return 'Lobectomy'
        if v=='pneumonectomy':return 'Pneumonectomy'
        return 'Other/uncategorized procedures'
    g['procedure_group']=c['Procedure'].map(proc_group)
    return g