"""
spec_model.py - SpecCNN: a 2D CNN on spectrograms, the second model type next to SeisCNN (raw waveform).

The spectrogram (how strong each frequency is at each moment) is computed inside the model, so SpecCNN takes the same
input as SeisCNN: (batch, 3 components, 4000 samples).
  STFT 2.56 s window, 0.64 s step -> 1-20 Hz kept (49 frequencies x 126 time steps) -> log -> standardized per trace
  over all 3 components together (keeps the relative strength of Z, N, E, P and S).
Train it with train_cnn.py: spec_scratch, spec_pre_C, spec_ft_C.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block2d(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.skip = nn.Conv2d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        y = F.gelu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        return self.pool(F.gelu(y + self.skip(x)))


class SpecCNN(nn.Module):
    """2D residual CNN. Output: one logit (explosion)."""

    def __init__(self, chans=(32, 64, 128, 224), drop=0.3, n_fft=128, hop=32, fs=50.0, fmin=1.0, fmax=20.0):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        freqs = torch.arange(n_fft // 2 + 1) * fs / n_fft
        keep = torch.where((freqs >= fmin) & (freqs <= fmax))[0]
        self.f0, self.f1 = int(keep[0]), int(keep[-1]) + 1
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        self.stem = nn.Sequential(nn.Conv2d(3, chans[0], 5, padding=2, bias=False), nn.BatchNorm2d(chans[0]), nn.GELU())
        blocks, cin, nf = [], chans[0], self.f1 - self.f0
        for c in chans:
            blocks.append(Block2d(cin, c))
            cin, nf = c, nf // 2
        self.blocks = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(2 * cin * nf, 1))

    def spectrogram(self, x):
        with torch.autocast(x.device.type, enabled=False):              # FFT needs float32
            b, c, n = x.shape
            s = torch.stft(x.float().reshape(b * c, n), self.n_fft, self.hop, window=self.window,
                           return_complex=True).abs()
            s = torch.log(s[:, self.f0:self.f1] + 1e-4).reshape(b, c, self.f1 - self.f0, -1)
            return (s - s.mean((1, 2, 3), keepdim=True)) / (s.std((1, 2, 3), keepdim=True) + 1e-5)

    def features(self, x):
        x = self.blocks(self.stem(self.spectrogram(x)))                 # (batch, channels, freq, time)
        return torch.cat([x.mean(-1), x.amax(-1)], 1).flatten(1)        # pool over time only, keep frequency

    def forward(self, x):
        return self.head(self.features(x)).squeeze(1)
