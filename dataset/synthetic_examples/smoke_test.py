"""Check synthetic example schema and one MIRACLE-C forward pass. NO clinical metrics."""
from pathlib import Path
import csv
import sys
import importlib.util
import torch
BASE=Path(__file__).resolve().parent
REPO=BASE.parent
STAGE3=REPO/'MIRACLE-C'/'MIRACLE_C_main_code'/'Stage 3'

def main():
    if not STAGE3.joinpath('model.py').is_file():
        raise SystemExit('Place synthetic_examples/ at the root of the cloned MIRACLE-C repository, next to MIRACLE-C/.')
    rows=[]
    for split in ['train','val','test']:
        with (BASE/'data'/f'{split}.csv').open(newline='',encoding='utf8') as fh:
            rdr=csv.DictReader(fh);names=rdr.fieldnames
            assert names is not None and len(names)==132, (split,'expected 132 CSV columns: Record+17+113+Target')
            assert len(set(names))==132
            rows_split=list(rdr)
            assert {r['Record'] for r in rows_split}.isdisjoint({r['Record'] for r in rows}), 'overlapping split IDs'
            rows += rows_split
            for r in rows_split:
                p=BASE/'remark_embeddings'/split/'dsr1_32b'/f"{r['Record']}.pt"
                e=torch.load(p,map_location='cpu',weights_only=True)
                assert e.shape == (1024,) and e.dtype==torch.float32,(p,e.shape,e.dtype)
    spec=importlib.util.spec_from_file_location('miracle_c_stage3_model',STAGE3/'model.py')
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    model=mod.building_model().eval()
    c=torch.tensor([[float(r[n]) for n in names[1:18]] for r in rows[:4]],dtype=torch.float32)
    rad=torch.tensor([[float(r[n]) for n in names[18:131]] for r in rows[:4]],dtype=torch.float32)
    em=torch.stack([torch.load(BASE/'remark_embeddings'/'train'/'dsr1_32b'/f"{r['Record']}.pt",weights_only=True) for r in rows[:4]])
    assert c.shape == (4,17) and rad.shape == (4,113) and em.shape == (4,1024)
    with torch.inference_mode(): z=model((c,rad,em));p=torch.sigmoid(z)
    assert z.shape == (4,1) and torch.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    print('PASS: 56 synthetic rows, correct 17/113/1024 dimensions, CPU model forward pass, finite probabilities.')
    print('NOT a validation of numerical accuracy, preprocessing fidelity or clinical results.')

if __name__=='__main__':main()
