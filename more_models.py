"""
more_models.py - extra network types for train_cnn.py (use the prefix with scratch: gru_scratch, trf_scratch, hyb_scratch).
All of them start with the same convolution blocks as SeisCNN and end with one logit (explosion).
  gru_  CNN + RNN: 6 convolution blocks, then a bidirectional GRU reads the 31 time steps in order
  trf_  CNN + transformer: 4 convolution blocks, then 3 transformer layers compare all 125 time steps with each other
  hyb_  hybrid: SeisCNN plus the 36 physics features of baseline_classic.py, joined before the last layer
"""
import torch
import torch.nn as nn


def build(base):
    """base = SeisCNN (passed in to avoid a circular import) -> dict prefix: class"""

    class GRUCNN(base):
        def __init__(self, hidden=160, drop=0.3):
            super().__init__(drop=drop)
            self.gru = nn.GRU(256, hidden, batch_first=True, bidirectional=True)
            self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(4 * hidden, 1))

        def features(self, x):
            x = self.blocks(self.stem(x)).transpose(1, 2)                  # (batch, 31 steps, 256)
            with torch.autocast(x.device.type, enabled=False):             # GRU in float32: works on every GPU
                x, _ = self.gru(x.float())
            return torch.cat([x.mean(1), x.amax(1)], 1)

    class TransCNN(base):
        def __init__(self, dim=128, layers=3, heads=4, drop=0.3):
            super().__init__(chans=(32, 64, 96, dim), drop=drop)
            self.pos = nn.Parameter(torch.randn(1, 125, dim) * 0.02)
            layer = nn.TransformerEncoderLayer(dim, heads, 4 * dim, 0.1, "gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(dim)

        def features(self, x):
            x = self.blocks(self.stem(x)).transpose(1, 2)                  # (batch, 125 steps, 128)
            x = self.norm(self.enc(x + self.pos))
            return torch.cat([x.mean(1), x.amax(1)], 1)

    class HybridCNN(base):
        uses_index = True                                                  # needs to know which recording it sees

        def __init__(self, n_feat=36, drop=0.3):
            super().__init__(drop=drop)
            self.register_buffer("mu", torch.zeros(n_feat))
            self.register_buffer("sd", torch.ones(n_feat))
            self.side = nn.Sequential(nn.Linear(n_feat, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.GELU())
            # BatchNorm puts both parts on the same scale; without it the 512 CNN values drown the 64 feature values
            self.head = nn.Sequential(nn.BatchNorm1d(512 + 64), nn.Dropout(drop), nn.Linear(512 + 64, 1))
            self.table = None

        def set_table(self, table, tr_idx):
            """table: (all recordings, 36); scaled with the training recordings only."""
            t = table[torch.as_tensor(tr_idx, device=table.device)]
            self.mu.copy_(t.mean(0))
            self.sd.copy_(t.std(0) + 1e-6)
            self.table = table

        def forward(self, x, idx):
            f = ((self.table[idx] - self.mu) / self.sd).clamp(-5, 5)
            return self.head(torch.cat([self.features(x), self.side(f)], 1)).squeeze(1)

    return {"gru_": GRUCNN, "trf_": TransCNN, "hyb_": HybridCNN}
