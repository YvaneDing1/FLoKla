"""Round 2 C2: exact Exp-4 local and frozen ProtT5 paths with Exp-2 multiscale CNN."""
from local_component_loader import core
import torch
from torch import nn

class Model(nn.Module):
 def __init__(self, kind, seed):
  super().__init__(); assert kind == 'C2_prott5_multiscale'
  with torch.random.fork_rng():
   torch.manual_seed(seed); original = core()['TransKla']()
  for name in ('token_emb', 'aux_proj', 'pos_emb', 'local_in'): setattr(self, name, getattr(original, name))
  with torch.random.fork_rng():
   torch.manual_seed(seed + 10000)
   self.branches = nn.ModuleList([nn.Conv1d(1280, c, k, padding=k//2) for c,k in ((43,3),(43,5),(42,7))])
   self.activation = nn.GELU()
   self.dropout = nn.Dropout(.1)
   self.conv2 = nn.Conv1d(128,128,3,padding=1)
  with torch.random.fork_rng():
   torch.manual_seed(seed + 20000)
   self.head = nn.Sequential(nn.Linear(256,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,1))
 def forward(self, ids, aux, h, valid):
  assert ids.shape[1] == 41 and h.shape[1:] == (41,1024) and valid[:,20].all()
  pos = torch.arange(41,device=ids.device)[None].expand(len(ids),-1)
  x = self.local_in(torch.cat((self.token_emb(ids),self.aux_proj(aux),self.pos_emb(pos)),dim=-1))
  assert x.shape[-1] == 256
  z = torch.cat((x,h),dim=-1).transpose(1,2)
  assert z.shape[1] == 1280
  mask = valid[:,None,:].to(z.dtype)
  z = torch.cat([self.activation(conv(z * mask)) for conv in self.branches],dim=1)
  assert z.shape[1:] == (128,41)
  z = self.activation(self.conv2(self.dropout(z) * mask))
  z = z.transpose(1,2)
  mean = (z * valid[:,:,None]).sum(1) / valid.sum(1,keepdim=True)
  return self.head(torch.cat((z[:,20],mean),dim=-1)).flatten()
