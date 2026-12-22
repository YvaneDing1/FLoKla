"""Exact AST-loaded TransKla with explicit auxiliary tensor interfaces. No dataset I/O."""
import ast,hashlib,math,random
from pathlib import Path
from typing import List,Tuple,Dict,Optional
import numpy as np
import torch
from torch import nn

def core():
 p=Path(__file__).resolve().with_name('local_encoding_reference.py')
 assert hashlib.sha256(p.read_bytes()).hexdigest()=='508da7db3babe6ac215c93cdd8873d8ace9f5c07ee7552eea6d02e827af01f1c'
 names={'AMINO','AA2IDX','PAD_IDX','X_IDX','HYDRO','CHARGE','aa_to_idx','seq_to_idx','DropPath','TransformerBlock','CrossAttention','TransKla','KlaDataset','WarmupCosineLR'}
 nodes=[n for n in ast.parse(p.read_text(encoding='utf-8')).body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
 ns=dict(torch=torch,nn=nn,np=np,random=random,math=math,Dataset=torch.utils.data.Dataset,List=List,Tuple=Tuple,Dict=Dict,Optional=Optional)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns);return ns

class Hybrid(nn.Module):
 def __init__(self,kind,seed):
  super().__init__();self.kind=kind
  with torch.random.fork_rng():
   torch.manual_seed(seed);self.base=core()['TransKla']()
  # Independent RNG for additions preserves the complete original initialization.
  with torch.random.fork_rng():
   torch.manual_seed(seed+10000)
   if kind=='G_PB_GUIDED':self.q=nn.Linear(512,128);self.k=nn.Linear(128,128);self.v=nn.Linear(128,128)
   if kind.startswith('L_'):
    self.q=nn.Linear(256,128);self.k=nn.Linear(128,128);self.v=nn.Linear(128,128);self.out=nn.Linear(128,256);self.gate=nn.Parameter(torch.tensor(-2.0))
    if kind=='L_PB_BILSTM':self.lstm=nn.LSTM(128,64,batch_first=True,bidirectional=True);self.drop=nn.Dropout(.1)
  assert kind in ['G_PB_MEAN','G_PB_GUIDED','L_PB_ATTN','L_PB_BILSTM']
 def forward(self,ids,aux,global_chunks,H,g,valid,regions=None):
  b=self.base;B,L=ids.shape
  x=b.local_in(torch.cat([b.token_emb(ids),b.aux_proj(aux),b.pos_emb(torch.arange(L,device=ids.device)[None].expand(B,-1))],-1));x=torch.cat([b.cls_token.expand(B,-1,-1),x],1)
  for blk in b.local_stack:x=blk(x)
  cls=x[:,:1]
  if self.kind.startswith('G_'):
   # Ragged protein pooling avoids padding to the longest protein in a site batch.
   pooled=[]
   for i,h in enumerate(H):
    tokens=[]
    for j,segment in enumerate(torch.tensor_split(h,8,dim=0)):
     assert len(segment)>0
     if self.kind=='G_PB_MEAN':tokens.append(segment.mean(0))
     else:
      score=(self.k(segment)*self.q(g[i,j])).sum(-1)/math.sqrt(128)
      tokens.append((score.softmax(0)[:,None]*self.v(segment)).sum(0))
    pooled.append(torch.stack(tokens))
   z=torch.stack(pooled)
   glob=b.global_token_proj(z)
  else:
   if self.kind=='L_PB_BILSTM':
    # Compact only actual residues, so left boundary padding never enters recurrence.
    lengths=valid.sum(-1).cpu();seq=[h[m] for h,m in zip(H,valid.bool())];packed=nn.utils.rnn.pack_sequence(seq,enforce_sorted=False);
    # Packed cuDNN LSTM runs FP32 explicitly; surrounding TransKla retains AMP.
    with torch.autocast('cuda',enabled=False):out,_=self.lstm(packed)
    out,_=nn.utils.rnn.pad_packed_sequence(out,batch_first=True)
    mapped=torch.zeros_like(H)
    for i,n in enumerate(lengths):mapped[i,valid[i].bool()]=out[i,:int(n)]
    H=self.drop(mapped)
   score=torch.einsum('bqd,bld->bql',self.q(cls),self.k(H))/math.sqrt(128);alpha=score.masked_fill(~valid[:,None,:].bool(),float('-inf')).softmax(-1)
   cls=cls+torch.sigmoid(self.gate)*self.out(alpha@self.v(H))
   gi,gm=global_chunks;glob=(b.token_emb(gi)*gm[:,:,:,None]).sum(2)/gm.sum(2,keepdim=True).clamp_min(1);glob=b.global_token_proj(glob)
  cls=b.cross2(b.cross1(cls,glob,glob),glob,glob);return b.head(cls).flatten()
