import torch.nn as nn

class TimeSeriesTransformer(nn.Module):
    def __init__(self,
                 d_model: int = 64,
                 nhead: int = 4,
                 num_layers: int = 2,
                 dim_feedforward: int = 128,
                 dropout: float = 0.2):     
        super().__init__()
        self.input_proj = nn.Linear(1, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )
        self.dropout = nn.Dropout(dropout)  
        self.output_proj = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_proj(x)     
        x = self.transformer(x)         
        x = self.dropout(x)       
        last_hidden = x[:, -1, :]
        out = self.output_proj(last_hidden)
        return out.squeeze(-1)