import torch
from torch import nn
from models.rhythmformer_src.RhythmFormer import RhythmFormer

class MainRhythmFormer(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = RhythmFormer()

    def forward(self, x):
        length = x.shape[1]
        pad = (-length) % 8
        if pad:
            tail = x[:, -1:].expand(-1, pad, -1, -1, -1)
            x = torch.cat((x, tail), dim=1)
        return self.model(x)[:, :length]