"""Models for sign classification from keypoint sequences.

Input  x          (B, T=64, F=142)  features from prepare_data.fix_length (pose xy, hands xyz, hand masks)
       frame_mask (B, T)            1 = real frame, 0 = padding
Output logits     (B, n_classes)

ConvTransformer : 1D-CNN front end -> Transformer encoder (padding frames masked via key_padding_mask)
                  -> masked mean pooling -> classifier.      ~1.4M parameters with the defaults.
GRUBaseline     : small bidirectional GRU (packed sequences) -> masked mean pooling -> classifier. Reference only.
"""
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

N_FEATURES = 142
SEQ_LEN = 64


def masked_mean(h, frame_mask):
    """h (B,T,D), frame_mask (B,T) -> (B,D) mean over real frames only."""
    m = frame_mask.unsqueeze(-1).to(h.dtype)
    return (h * m).sum(1) / m.sum(1).clamp(min=1.0)


class ConvBlock(nn.Module):
    """Conv1d over time + LayerNorm (no BatchNorm: padded frames would pollute the statistics)."""

    def __init__(self, c_in, c_out, k=5):
        super().__init__()
        self.conv = nn.Conv1d(c_in, c_out, k, padding=k // 2)
        self.norm = nn.LayerNorm(c_out)
        self.act = nn.GELU()

    def forward(self, x, m):                       # x (B,T,C), m (B,T,1)
        x = self.conv((x * m).transpose(1, 2)).transpose(1, 2)
        return self.act(self.norm(x)) * m


class ConvTransformer(nn.Module):
    def __init__(self, in_dim=N_FEATURES, n_classes=151, d_model=192, n_layers=3, n_heads=4,
                 ff_dim=512, dropout=0.2, kernel=5, seq_len=SEQ_LEN):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.conv1 = ConvBlock(in_dim, d_model, kernel)
        self.conv2 = ConvBlock(d_model, d_model, kernel)
        self.pos = nn.Parameter(torch.zeros(1, seq_len, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, ff_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, norm=nn.LayerNorm(d_model),
                                             enable_nested_tensor=False)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x, frame_mask):
        m = frame_mask.unsqueeze(-1).to(x.dtype)
        h = self.in_norm(x) * m
        h = self.conv2(self.conv1(h, m), m)
        h = self.drop(h + self.pos[:, : h.size(1)])
        h = self.encoder(h, src_key_padding_mask=(frame_mask == 0))   # True = ignore this frame
        return self.head(masked_mean(h, frame_mask))


class GRUBaseline(nn.Module):
    def __init__(self, in_dim=N_FEATURES, n_classes=151, hidden=128, n_layers=2, dropout=0.2):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim)
        self.gru = nn.GRU(in_dim, hidden, n_layers, batch_first=True, bidirectional=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden, n_classes)

    def forward(self, x, frame_mask):
        T = x.size(1)
        lengths = frame_mask.sum(1).long().clamp(min=1).cpu()
        packed = pack_padded_sequence(self.in_norm(x), lengths, batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=T)
        return self.head(self.drop(masked_mean(h, frame_mask)))


MODELS = {"cnn_transformer": ConvTransformer, "gru": GRUBaseline}


def build_model(name, n_classes=151, **kw):
    return MODELS[name](n_classes=n_classes, **kw)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
