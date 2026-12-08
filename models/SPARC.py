"""SPARC: Spectral Partial-channel Adaptive Residual Correction for GTR.

SPARC keeps the GTR forecasting path unchanged and adds a lightweight
cross-channel correction to the GTR representation H (B, C, T):

1. Band splitting: every channel is split into M frequency bands (log-spaced
   rFFT bins); the C*M band signals are mixed as "virtual channels".
2. Adaptive latent-group channel mixing: for each sample and each temporal
   patch, the virtual-channel tokens are softly written into K learned latent
   groups and every token reads back from the groups it matches best.  The
   cost is O(B * P * N * K * D), linear in the number N = C*M of tokens.
3. Residual correction: a gated, zero-initialized decoder turns the read-back
   context into an additive correction, so a new SPARC model computes exactly
   the same function as the GTR it is built on (see models/GTR.py).

The two-stage residual training (warm start from a trained GTR, GTR frozen for
the first epochs) lives in exp/exp_main.py.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.GTR import GTR


def band_edges(length, num_bands):
    """Log-spaced rFFT bin edges that split [0, length // 2] into bands.

    The lowest band holds the mean and the trend, the highest one the
    short-period variation.  Duplicate edges are merged, so very short inputs
    may produce fewer bands than requested.
    """
    num_bins = length // 2 + 1
    edges = [0]
    for m in range(1, num_bands):
        edge = int(round(num_bins ** (m / num_bands)))
        if edges[-1] < edge < num_bins:
            edges.append(edge)
    edges.append(num_bins)
    return edges


def split_bands(x, edges):
    """Split x (B, C, T) into band-limited signals (B, C, M, T).

    The bands partition the rFFT bins, so the band signals sum back to x.
    """
    length = x.shape[-1]
    spectrum = torch.fft.rfft(x, dim=-1)
    parts = []
    for start, stop in zip(edges[:-1], edges[1:]):
        band = torch.zeros_like(spectrum)
        band[..., start:stop] = spectrum[..., start:stop]
        parts.append(torch.fft.irfft(band, n=length, dim=-1))
    return torch.stack(parts, dim=2)


class SPARCModule(nn.Module):
    """Band splitting plus patch-wise latent-group channel mixing.

    Permutation-equivariant over channels: it groups tokens only by how a
    patch looks, never by a fixed channel identity.
    """

    def __init__(self, patch_len=16, hidden_dim=32, num_latents=8,
                 dropout=0.1, temperature=0.2, num_bands=4, seq_len=0):
        super().__init__()
        if patch_len <= 0:
            raise ValueError('sparc_patch_len must be positive')
        if hidden_dim <= 0:
            raise ValueError('sparc_dim must be positive')
        if num_latents <= 0:
            raise ValueError('sparc_latents must be positive')
        if temperature <= 0:
            raise ValueError('sparc_temperature must be positive')
        if num_bands <= 0:
            raise ValueError('sparc_bands must be positive')

        self.patch_len = patch_len
        self.hidden_dim = hidden_dim
        self.num_latents = num_latents
        self.temperature = temperature

        # Each token is a patch plus the log-magnitude of its rFFT.
        spectral_dim = patch_len // 2 + 1
        self.patch_encoder = nn.Sequential(
            nn.Linear(patch_len + spectral_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )
        self.latent_queries = nn.Parameter(torch.empty(num_latents, hidden_dim))
        nn.init.normal_(self.latent_queries, std=hidden_dim ** -0.5)

        # A sample/patch/token-specific gate prevents forced channel mixing.
        self.gate = nn.Linear(hidden_dim, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

        self.dropout = nn.Dropout(dropout)
        self.patch_decoder = nn.Linear(hidden_dim, patch_len)
        # Zero decoder: SPARC initially contributes exactly zero.
        nn.init.zeros_(self.patch_decoder.weight)
        nn.init.zeros_(self.patch_decoder.bias)

        # Band splitting.  A learnable band embedding tells the groups which
        # band a token carries.  With num_bands = 1 the raw channels are mixed.
        self.band_edges = None
        self.band_emb = None
        if num_bands > 1:
            if seq_len <= 0:
                raise ValueError('band splitting needs the input length')
            self.band_edges = band_edges(seq_len, num_bands)
            self.band_emb = nn.Parameter(torch.empty(len(self.band_edges) - 1, hidden_dim))
            nn.init.normal_(self.band_emb, std=hidden_dim ** -0.5)

        # Kept for analysis and figures; detached tensors filled in forward.
        self.last_latent_for_channel = None
        self.last_channel_to_latent = None
        self.last_gate = None

    def forward(self, x):
        """Return a cross-channel correction for x shaped (B, C, T)."""
        if self.band_edges is not None:
            batch, channels, length = x.shape
            bands = split_bands(x, self.band_edges)  # (B, C, M, T)
            num_bands = bands.shape[2]
            correction = self._mix(bands.reshape(batch, channels * num_bands, length))
            # The corrections of a channel's bands are summed back.
            return correction.view(batch, channels, num_bands, length).sum(dim=2)
        return self._mix(x)

    def _mix(self, x):
        """Mix the tokens of x shaped (B, N, T); N is C or C*M."""
        batch, channels, length = x.shape
        pad = (-length) % self.patch_len
        if pad:
            # Replication avoids injecting artificial zeros at the final patch.
            x = F.pad(x, (0, pad), mode='replicate')

        patches = x.unfold(-1, self.patch_len, self.patch_len)
        # (B, N, P, L) -> (B, P, N, L)
        patches = patches.permute(0, 2, 1, 3).contiguous()

        spectrum = torch.log1p(torch.abs(torch.fft.rfft(patches, dim=-1)))
        h = self.patch_encoder(torch.cat([patches, spectrum], dim=-1))  # (B, P, N, D)
        if self.band_emb is not None:
            # Tokens are ordered channel-major: (c0 b0, c0 b1, ..., c1 b0, ...).
            num_bands = self.band_emb.shape[0]
            h = h + self.band_emb.repeat(channels // num_bands, 1)[None, None]

        # Soft grouping by cosine similarity divided by the temperature.
        h_norm = F.normalize(h, dim=-1)
        q_norm = F.normalize(self.latent_queries, dim=-1)
        scores = torch.einsum('bpcd,kd->bpck', h_norm, q_norm) / self.temperature
        # Write: every group collects the tokens of its patch (softmax over tokens).
        channel_to_latent = F.softmax(scores, dim=2)
        latent_tokens = torch.einsum('bpck,bpcd->bpkd', channel_to_latent, h)
        # Read: every token reads from the groups it matches (softmax over groups).
        latent_for_channel = F.softmax(scores, dim=-1)
        mixed = torch.einsum('bpck,bpkd->bpcd', latent_for_channel, latent_tokens)

        gate = torch.sigmoid(self.gate(h))
        correction = self.patch_decoder(self.dropout((mixed - h) * gate))
        # (B, P, N, L) -> (B, N, P*L) -> original length
        correction = correction.permute(0, 2, 1, 3).contiguous()
        correction = correction.view(batch, channels, -1)[..., :length]

        self.last_latent_for_channel = latent_for_channel.detach()
        self.last_channel_to_latent = channel_to_latent.detach()
        self.last_gate = gate.detach()
        return correction


def build_sparc(configs, seq_len):
    """SPARC module configured by the --sparc_* flags.

    Shared by SPARC on GTR and by the other GTR hosts (DLinear, iTransformer),
    so every host gets the identical correction module.
    """
    return SPARCModule(
        patch_len=getattr(configs, 'sparc_patch_len', 16),
        hidden_dim=getattr(configs, 'sparc_dim', 32),
        num_latents=getattr(configs, 'sparc_latents', 8),
        dropout=getattr(configs, 'sparc_dropout', 0.1),
        temperature=getattr(configs, 'sparc_temperature', 0.2),
        num_bands=getattr(configs, 'sparc_bands', 4),
        seq_len=seq_len,
    )


class Model(nn.Module):
    """GTR plus the SPARC correction of its representation."""

    def __init__(self, configs):
        super().__init__()

        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.enc_in = configs.enc_in
        self.cycle_len = configs.cycle
        self.d_model = configs.d_model
        self.dropout = configs.dropout
        self.use_revin = configs.use_revin
        self.individual = configs.individual

        # Same construction order as models/GTR.py, so the GTR parameters get
        # identical initialization for the same random seed.
        self.Q = nn.Parameter(torch.zeros(self.cycle_len, self.enc_in), requires_grad=True)
        self.GTR = GTR(d_series=self.seq_len, c=self.enc_in, CI=self.individual)
        self.input_proj = nn.Linear(self.seq_len, self.d_model)
        self.model = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )
        self.output_proj = nn.Sequential(
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model, self.pred_len),
        )

        # Built last so it cannot perturb the seeded GTR initialization above.
        self.SPARC = build_sparc(configs, self.seq_len)

    def forward(self, x, cycle_index):
        if self.use_revin:
            seq_mean = torch.mean(x, dim=1, keepdim=True)
            seq_var = torch.var(x, dim=1, keepdim=True) + 1e-5
            x = (x - seq_mean) / torch.sqrt(seq_var)

        gather_index = (cycle_index.view(-1, 1) +
                        torch.arange(self.seq_len, device=cycle_index.device).view(1, -1)) % self.cycle_len
        query_input = self.Q[gather_index].permute(0, 2, 1)

        x_input = x.permute(0, 2, 1)  # (B, C, T)
        gtr_features = x_input + self.GTR(x_input, query_input)  # H
        enhanced_features = gtr_features + self.SPARC(gtr_features)

        input_proj = self.input_proj(enhanced_features)
        hidden = self.model(input_proj)
        output = self.output_proj(hidden + input_proj).permute(0, 2, 1)

        if self.use_revin:
            output = output * torch.sqrt(seq_var) + seq_mean
        return output
