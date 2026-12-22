"""Locked C2-BiGRU local encoder and readout with one fusion change."""
import torch
from torch import nn

from local_encoder import Model as C2

FUSIONS = {'C2_BiGRU': 'concat', 'M1_BranchLayerNorm': 'branch_layernorm',
           'M2_EqualProjection': 'equal_projection'}


class Model(nn.Module):
    def __init__(self, seed, fusion_type='concat'):
        super().__init__()
        assert fusion_type in FUSIONS.values()
        self.fusion_type = fusion_type
        original = C2('C2_prott5_multiscale', seed)
        for name in ('token_emb', 'aux_proj', 'pos_emb', 'local_in'):
            setattr(self, name, getattr(original, name))
        with torch.random.fork_rng():
            torch.manual_seed(seed + 10000)
            self.lstm = nn.GRU(1280, 256, num_layers=2, bidirectional=True,
                               batch_first=True, dropout=0.)
        with torch.random.fork_rng():
            torch.manual_seed(seed + 20000)
            self.head = nn.Sequential(nn.Linear(1024, 128), nn.GELU(),
                                      nn.Dropout(.2), nn.Linear(128, 1))
        with torch.random.fork_rng():
            torch.manual_seed(seed + 30000)
            if fusion_type == 'branch_layernorm':
                self.local_norm = nn.LayerNorm(256)
                self.prot_norm = nn.LayerNorm(1024)
            elif fusion_type == 'equal_projection':
                self.local_projection = nn.Linear(256, 640, bias=True)
                self.prot_projection = nn.Linear(1024, 640, bias=True)

    def branch_features(self, ids, aux, h):
        pos = torch.arange(41, device=ids.device)[None].expand(len(ids), -1)
        local = self.local_in(torch.cat((self.token_emb(ids), self.aux_proj(aux),
                                         self.pos_emb(pos)), dim=-1))
        if self.fusion_type == 'branch_layernorm':
            h = self.prot_norm(h.to(local.dtype))
            local = self.local_norm(local)
        elif self.fusion_type == 'equal_projection':
            h = self.prot_projection(h.to(local.dtype))
            local = self.local_projection(local)
        return local, h

    def inputs(self, ids, aux, h, valid):
        local, h = self.branch_features(ids, aux, h)
        return torch.cat((local, h), dim=-1) * valid[:, :, None]

    def forward(self, ids, aux, h, valid):
        assert valid[:, 20].all()
        z, _ = self.lstm(self.inputs(ids, aux, h, valid))
        mean = (z * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
        return self.head(torch.cat((z[:, 20], mean), dim=-1)).flatten()
