"""Training objectives for GTR and SPARC.

``--loss`` picks the point-wise loss in the time domain:
    mse      plain MSE (the GTR default)
    mae      L1

``--loss_freq a`` (0 <= a <= 1) mixes in a frequency-domain term in the style
of FreDF (Wang et al., ICLR 2025):
    loss = a * mean |rfft(pred) - rfft(true)| + (1 - a) * time_loss
The FFT runs along the forecast horizon.  a = 0 gives back the time-domain
loss exactly.  The FD-L1 loss of the paper is ``--loss mae --loss_freq 0.5``.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


TIME_LOSSES = ('mse', 'mae')


class ForecastLoss(nn.Module):
    def __init__(self, kind='mse', freq_weight=0.0):
        super().__init__()
        if kind not in TIME_LOSSES:
            raise ValueError('--loss must be one of {}, got {}'.format(TIME_LOSSES, kind))
        if not 0.0 <= freq_weight <= 1.0:
            raise ValueError('--loss_freq must be in [0, 1], got {}'.format(freq_weight))
        self.kind = kind
        self.freq_weight = freq_weight

    def time_loss(self, pred, true):
        if self.kind == 'mse':
            return F.mse_loss(pred, true)
        return F.l1_loss(pred, true)

    def forward(self, pred, true):
        loss = self.time_loss(pred, true)
        if self.freq_weight > 0:
            # (B, S, C): transform along the horizon S.
            freq = (torch.fft.rfft(pred, dim=1) - torch.fft.rfft(true, dim=1)).abs().mean()
            loss = self.freq_weight * freq + (1 - self.freq_weight) * loss
        return loss
