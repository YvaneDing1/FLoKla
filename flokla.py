"""Portable FLoKla inference, metric replay and training entry points."""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
from sklearn import metrics

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"model_code"))
from flokla_model import Model
from local_component_loader import core

SEEDS = (42,123,2026)
TESTS = ("test_balanced","cross_species","PXD060185")
KEYS = ["site_id","Protein_ID","Position"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8<<20),b""):
            h.update(block)
    return h.hexdigest()


def sites(cohort):
    table = pd.read_csv(ROOT/f"data/{cohort}/sites.csv")
    assert table.site_id.is_unique and set(table.Label)=={0,1}
    return table


class Features:
    def __init__(self, cohort, rows):
        self.folder = ROOT/f"features/{cohort}"
        if (self.folder/"ids.npy").exists():
            self.arrays = [np.load(self.folder/f"{key}.npy",mmap_mode="r")
                           for key in ("ids","physchem","prott5","valid")]
            assert all(len(x)==len(rows) for x in self.arrays)
            return
        self.arrays = None
        self.rows = list(rows.itertuples(index=False))
        entries = (ROOT/f"data/{cohort}/proteins.fasta").read_text().split(">")[1:]
        self.sequences = {e.splitlines()[0]:"".join(e.splitlines()[1:]) for e in entries}
        self.vectors = {pid:np.load(self.folder/(hashlib.sha256(pid.encode()).hexdigest()+".npy"),mmap_mode="r")
                        for pid in self.sequences}
        self.constants = core()

    def batch(self, indices, device):
        if self.arrays is not None:
            return tuple(torch.from_numpy(np.asarray(x[indices])).to(device) for x in self.arrays)
        rows = []
        for i in indices:
            row = self.rows[i]
            pid = row.Protein_ID
            seq = self.sequences[pid]
            positions = np.arange(row.Position-21,row.Position+20)
            valid = (positions>=0)&(positions<len(seq))
            window = "".join(seq[j] if m else "X" for j,m in zip(positions, valid))
            assert window[20]=="K"
            h = np.zeros((41,1024),dtype=np.float16)
            h[valid] = self.vectors[pid][positions[valid]]
            aux = [[self.constants[k].get(c,0.) for k in ("HYDRO","CHARGE")] for c in window]
            rows.append((self.constants["seq_to_idx"](window),np.array(aux,np.float32),h,valid))
        return tuple(torch.from_numpy(np.asarray(a)).to(device) for a in zip(*rows))


def predict(network, data, n, device):
    network.eval()
    with torch.inference_mode():
        return np.concatenate([torch.sigmoid(network(*data.batch(
            np.arange(i,min(n,i+32)),device))).cpu().numpy() for i in range(0,n,32)])


def metrics_row(y,p):
    c=p>=.5
    tn,fp,fn,tp=metrics.confusion_matrix(y,c,labels=[0,1]).ravel()
    return dict(AUC=metrics.roc_auc_score(y,p), AP=metrics.average_precision_score(y,p),
        MCC=metrics.matthews_corrcoef(y,c), Sn=tp/(tp+fn), Sp=tn/(tn+fp),
        ACC=metrics.accuracy_score(y,c), Precision=metrics.precision_score(y,c,zero_division=0),
        F1=metrics.f1_score(y,c), BACC=metrics.balanced_accuracy_score(y,c),
        TP=tp,TN=tn,FP=fp,FN=fn)


def evaluate(cohorts,out,device,from_predictions,checkpoint=None,seed_override=42):
    out.mkdir(parents=True,exist_ok=False)
    results, comparisons = [], []
    for cohort in cohorts:
        rows = sites(cohort)
        data = None if from_predictions else Features(cohort,rows)
        masks = {cohort:np.ones(len(rows),bool)}
        if cohort=="cross_species":
            for species in rows["Species"].unique():
                masks[f"natural / {species}"] = rows.Species.eq(species)
        for seed in ((seed_override,) if checkpoint else SEEDS):
            ref=pd.read_csv(ROOT/f"reference/{cohort}/seed{seed}.csv")
            assert rows[KEYS].equals(ref[KEYS])
            expected=ref.probability.to_numpy()
            if from_predictions:
                p=expected
            else:
                network=Model(seed,"equal_projection")
                weight_file = checkpoint or ROOT/f"weights/seed{seed}.pt"
                network.load_state_dict(torch.load(weight_file,weights_only=True,map_location="cpu"))
                p=predict(network.to(device),data,len(rows),device)
                rows[KEYS].assign(probability=p).to_csv(out/f"{cohort}_seed{seed}.csv",index=False)
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            for name,mask in masks.items():
                y=rows.Label.to_numpy()[mask]
                actual=metrics_row(y,p[mask])
                results.append(dict(cohort=name,seed=seed,sites=len(y),**actual))
                reference=metrics_row(y,expected[mask])
                comparisons.append(dict(cohort=name,seed=seed,max_probability_delta=float(np.abs(p[mask]-expected[mask]).max()),
                    auc_delta=actual["AUC"]-reference["AUC"],ap_delta=actual["AP"]-reference["AP"]))
        print("COMPLETE",cohort,len(rows),flush=True)
    frame=pd.DataFrame(results)
    frame.to_csv(out/"per_seed.csv",index=False)
    frame.groupby("cohort",sort=False)[list(metrics_row([0,1],np.array([.1,.9])))[:9]].agg(
        ["mean","std"]).to_csv(out/"mean_sd.csv")
    pd.DataFrame(comparisons).to_csv(out/"reference_deltas.csv",index=False)


def train(seed,out,epochs):
    if not torch.cuda.is_available():
        raise RuntimeError("Training in the original FP16 AMP configuration requires CUDA.")
    out.mkdir(parents=True,exist_ok=False)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    rows,valid=sites("train"),sites("validation")
    train_data,val_data=Features("train",rows),Features("validation",valid)
    device="cuda"
    network=Model(seed,"equal_projection").to(device)
    optimizer=torch.optim.AdamW(network.parameters(),lr=2e-4,weight_decay=.01,foreach=False,fused=False)
    scheduler=core()["WarmupCosineLR"](optimizer,5,40,1e-6)
    scaler=torch.amp.GradScaler("cuda")
    ema={k:v.detach().clone() for k,v in network.state_dict().items()}
    sampler=torch.Generator().manual_seed(seed)
    labels=rows.Label.to_numpy(np.float32)
    best,wait,history=-1.,0,[]
    for epoch in range(1,epochs+1):
        network.train()
        loss_sum=0.
        for batch in torch.randperm(len(rows),generator=sampler).split(32):
            ix=batch.numpy()
            optimizer.zero_grad(set_to_none=True)
            y=torch.from_numpy(labels[ix]).to(device)
            with torch.autocast("cuda",dtype=torch.float16):
                logits=network(*train_data.batch(ix,device))
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits,y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            scaler.step(optimizer)
            scaler.update()
            loss_sum+=float(loss.detach())*len(ix)
            with torch.no_grad():
                for k,v in network.state_dict().items():
                    ema[k].mul_(.995).add_(v,alpha=.005) if v.is_floating_point() else ema[k].copy_(v)
        weights={k:v.detach().clone() for k,v in network.state_dict().items()}
        network.load_state_dict(ema)
        p=predict(network,val_data,len(valid),device)
        network.load_state_dict(weights)
        auc=metrics.roc_auc_score(valid.Label,p)
        ap=metrics.average_precision_score(valid.Label,p)
        history.append(dict(epoch=epoch,train_loss=loss_sum/len(rows),AUC=auc,AP=ap,
                            lr=optimizer.param_groups[0]["lr"]))
        pd.DataFrame(history).to_csv(out/"history.csv",index=False)
        if auc>best:
            best,wait=auc,0
            torch.save({k:v.cpu().clone() for k,v in ema.items()},out/"best.pt")
            valid.assign(probability=p).to_csv(out/"best_validation_predictions.csv",index=False)
            (out/"best.json").write_text(json.dumps(dict(epoch=epoch,AUC=auc,AP=ap)))
        else:
            wait+=1
        scheduler.step()
        print(history[-1],flush=True)
        if wait>=10:
            break


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("verify","replay","infer","train"))
    parser.add_argument("--cohort",choices=("all",*TESTS),default="test_balanced")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output",type=Path,default=Path("reproduction_output"))
    parser.add_argument("--seed",choices=SEEDS,type=int,default=42)
    parser.add_argument("--checkpoint",type=Path,help="for infer only; evaluate one custom checkpoint and --seed")
    parser.add_argument("--epochs",choices=range(1,41),type=int,default=40)
    args=parser.parse_args()
    if args.checkpoint and args.action!="infer":
        parser.error("--checkpoint requires infer")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=False
    if args.action=="verify":
        lines=(ROOT/"SHA256SUMS.txt").read_text().splitlines()
        for line in lines:
            expected,path=line.split("  ",1)
            assert sha(ROOT/path)==expected,path
        print("VERIFIED",len(lines))
    elif args.action=="train":
        train(args.seed,args.output,args.epochs)
    else:
        evaluate(TESTS if args.cohort=="all" else (args.cohort,),args.output,args.device,
                 args.action=="replay",args.checkpoint,args.seed)


if __name__=="__main__":
    main()
