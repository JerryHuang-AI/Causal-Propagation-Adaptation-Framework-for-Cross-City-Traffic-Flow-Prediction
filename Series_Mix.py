import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalLSTM(nn.Module):
    """双层时序 LSTM + 时间注意力池化 + FFN，带残差连接。"""

    def __init__(self, input_dim, lstm_hidden, output_dim):
        super().__init__()
        self.input_dim = input_dim
        self.lstm_hidden = lstm_hidden
        self.output_dim = output_dim

        self.lstm = nn.LSTM(
            input_dim,
            lstm_hidden,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )
        self.lstm_ln = nn.LayerNorm(lstm_hidden)

        self.time_attn = nn.Linear(lstm_hidden, 1)
        self.feed_forward = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(lstm_hidden * 4, lstm_hidden),
        )
        self.ffn_ln = nn.LayerNorm(lstm_hidden)

        self.temporal_proj = nn.Linear(lstm_hidden, output_dim)
        self.output_ln = nn.LayerNorm(output_dim)

        self.residual_proj = nn.Sequential(
            nn.Linear(12, lstm_hidden),
            nn.GELU(),
            nn.Linear(lstm_hidden, output_dim),
        )

    def forward(self, x):
        """
        Args:
            x: [B, T, N]
        Returns:
            output: [B, output_dim, N]
        """
        B, T, N = x.shape
        total_nodes = B * N

        x_temporal = x.permute(0, 2, 1).reshape(total_nodes, T, self.input_dim)
        lstm_out, _ = self.lstm(x_temporal)
        lstm_out = self.lstm_ln(lstm_out)

        attn_logits = self.time_attn(lstm_out).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        temporal_features = torch.bmm(
            attn_weights.unsqueeze(1), lstm_out
        ).squeeze(1)

        temporal_features = temporal_features + self.feed_forward(temporal_features)
        temporal_features = self.ffn_ln(temporal_features)
        temporal_features = self.temporal_proj(temporal_features)

        x_for_residual = x.reshape(total_nodes, T)
        residual = self.residual_proj(x_for_residual)
        temporal_features = temporal_features + 0.2 * residual

        temporal_features = self.output_ln(temporal_features)
        temporal_features = F.gelu(temporal_features)

        output = temporal_features.reshape(B, N, self.output_dim).permute(0, 2, 1)
        return output
