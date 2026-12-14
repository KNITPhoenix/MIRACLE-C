"""Generate demonstrably fake MIRACLE-C-shaped data; NEVER use for research claims."""
import csv
import json
import os
from pathlib import Path
import numpy as np
import torch

BASE = Path(__file__).resolve().parent
REPO = BASE.parent
SEED = 20261214
CLINICAL_FALLBACK = [
    'Age','BMI','FEV1 Predicted','DLCO Predicted','Pack-Years Of Cigarette Use',
    'Gender','Prior Cardiothoracic Surgery','Preoperative Chemo - Current Malignancy',
    'Preoperative Thoracic Radiation Therapy','Cigarette Smoking','ECOG Score',
    'ASA Classification','Tumor size','Clinical Staging - Lung Cancer - T',
    'Clinical Staging - Lung Cancer - N','Clinical Staging - Lung Cancer - M','Procedure'
]
RAD_GROUPS = {
 'diagnostics_': '''Image-interpolated_Maximum Image-interpolated_Mean Image-interpolated_Minimum Image-original_Maximum Image-original_Mean Image-original_Minimum Mask-interpolated_Maximum Mask-interpolated_Mean Mask-interpolated_Minimum Mask-interpolated_VolumeNum Mask-interpolated_VoxelNum Mask-original_VolumeNum Mask-original_VoxelNum''',
 'original_firstorder_': '''10Percentile 90Percentile Energy Entropy InterquartileRange Kurtosis Maximum Mean MeanAbsoluteDeviation Median Minimum Range RobustMeanAbsoluteDeviation RootMeanSquared Skewness TotalEnergy Uniformity Variance''',
 'original_glcm_': '''Autocorrelation ClusterProminence ClusterShade ClusterTendency Contrast Correlation DifferenceAverage DifferenceEntropy DifferenceVariance Id Idm Idmn Idn Imc1 Imc2 InverseVariance JointAverage JointEnergy JointEntropy MaximumProbability SumEntropy SumSquares''',
 'original_gldm_': '''DependenceEntropy DependenceNonUniformity DependenceNonUniformityNormalized DependenceVariance GrayLevelNonUniformity GrayLevelVariance HighGrayLevelEmphasis LargeDependenceEmphasis LargeDependenceHighGrayLevelEmphasis LargeDependenceLowGrayLevelEmphasis LowGrayLevelEmphasis SmallDependenceEmphasis SmallDependenceHighGrayLevelEmphasis SmallDependenceLowGrayLevelEmphasis''',
 'original_glrlm_': '''GrayLevelNonUniformity GrayLevelNonUniformityNormalized GrayLevelVariance HighGrayLevelRunEmphasis LongRunEmphasis LongRunHighGrayLevelEmphasis LongRunLowGrayLevelEmphasis LowGrayLevelRunEmphasis RunEntropy RunLengthNonUniformity RunLengthNonUniformityNormalized RunPercentage RunVariance ShortRunEmphasis ShortRunHighGrayLevelEmphasis ShortRunLowGrayLevelEmphasis''',
 'original_glszm_': '''GrayLevelNonUniformity GrayLevelNonUniformityNormalized GrayLevelVariance HighGrayLevelZoneEmphasis LargeAreaEmphasis LargeAreaHighGrayLevelEmphasis LargeAreaLowGrayLevelEmphasis LowGrayLevelZoneEmphasis SizeZoneNonUniformity SizeZoneNonUniformityNormalized SmallAreaEmphasis SmallAreaHighGrayLevelEmphasis SmallAreaLowGrayLevelEmphasis ZoneEntropy ZonePercentage ZoneVariance''',
 'original_shape_': '''Elongation Flatness LeastAxisLength MajorAxisLength Maximum2DDiameterColumn Maximum2DDiameterRow Maximum2DDiameterSlice Maximum3DDiameter MeshVolume MinorAxisLength Sphericity SurfaceArea SurfaceVolumeRatio VoxelVolume'''
}
RADIOMICS_FALLBACK = [pre + field for pre, raw in RAD_GROUPS.items() for field in raw.split()]

def read_feature_json(file, key, fallback):
    if file.is_file():
        return json.loads(file.read_text(encoding='utf-8'))[key]
    return fallback

def main():
    clinical = read_feature_json(REPO/'dataset'/'clinical_features.json','clinical_features',CLINICAL_FALLBACK)
    radiomics = read_feature_json(REPO/'dataset'/'radiomics_features.json','radiomics_features',RADIOMICS_FALLBACK)
    assert len(clinical) == 17 and len(set(clinical)) == 17, 'Clinical feature count must be 17'
    assert len(radiomics) == 113 and len(set(radiomics)) == 113, 'Radiomics feature count must be 113'
    assert radiomics == RADIOMICS_FALLBACK, 'The synthetic generator fallback radiomics order differs from your live schema. Resolve before use.'
    assert clinical == CLINICAL_FALLBACK, 'The clinical schema differs from the documented schema. Resolve before use.'
    rng = np.random.default_rng(SEED)
    # Small sample intentionally unrelated to source cohort prevalence, data-generating process, or model performance.
    sizes = {'train': 32, 'val': 12, 'test': 12}
    for split, n in sizes.items():
        out_csv = BASE/'data'/f'{split}.csv'
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        embed_root = BASE/'remark_embeddings'/split/'dsr1_32b'
        embed_root.mkdir(parents=True,exist_ok=True)
        with out_csv.open('w',newline='',encoding='utf-8') as fh:
            wr=csv.DictWriter(fh,fieldnames=['Record',*clinical,*radiomics,'Target']);wr.writeheader()
            remarks=[]
            for i in range(n):
                record=f'SYNTH_{split.upper()}_{i+1:04d}'
                # The 17 numeric fields are fake and include simplified categorical encodings.
                vals=[
                    int(rng.integers(35,90)),float(round(rng.uniform(18,40),3)),float(round(rng.uniform(35,120),3)),
                    float(round(rng.uniform(30,110),3)),float(round(rng.uniform(0,100),3)),
                    int(rng.integers(0,2)),int(rng.integers(0,2)),int(rng.integers(0,2)),
                    int(rng.integers(0,2)),int(rng.integers(0,3)),int(rng.integers(0,3)),
                    int(rng.integers(0,5)),int(rng.integers(0,4)),int(rng.integers(0,5)),
                    int(rng.integers(0,4)),int(rng.integers(0,2)),int(rng.integers(0,8))]
                rv=rng.normal(0,1,size=113).astype(np.float32)
                record_data={'Record':record,'Target':int(i%2)}
                record_data.update({key:float(val) for key,val in zip(clinical,vals)})
                record_data.update({key:float(round(float(val),5)) for key,val in zip(radiomics,rv)})
                wr.writerow(record_data)
                # Random fake tensor with required length; NOT an actual encoded clinical remark.
                embedding=torch.from_numpy(rng.normal(0,0.1,size=1024).astype(np.float32))
                torch.save(embedding,embed_root/f'{record}.pt')
                remarks.append({'Record':record,'Remark':'SYNTHETIC EXAMPLE ONLY. This sentence is unrelated to real patients.'})
        with (BASE/'data'/f'{split}_text_remarks.csv').open('w',newline='',encoding='utf-8') as fh:
            wr=csv.DictWriter(fh,fieldnames=['Record','Remark']);wr.writeheader();wr.writerows(remarks)
    manifest={
       'synthetic':True,'seed':SEED,'n_by_split':sizes,'clinical_count':len(clinical),
       'radiomics_count':len(radiomics),'embedding_size':1024,
       'note':'No patient records, real CT images, remark representations, patient outcome patterns or published predictions. NOT for clinical research conclusions.'}
    (BASE/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print('Generated',sum(sizes.values()),'synthetic example rows with 1024-element embedding tensors.')

if __name__ == '__main__':main()
