from torch import nn


class SmallMLP(nn.Module):
    """Feed-forward block used by the manuscript Full ESA encoder."""

    def __init__(
        self,
        in_dim,
        inter_dim,
        out_dim,
        dropout_p=0.0,
        num_layers=2,
        use_ln=False,
    ):
        super().__init__()

        layers = []
        if num_layers == 1:
            layers = [
                nn.Linear(in_dim, out_dim),
                nn.Dropout(p=dropout_p) if dropout_p > 0 else nn.Identity(),
                nn.Mish(),
            ]
        else:
            for i in range(num_layers):
                if i == 0:
                    layers.append(nn.Linear(in_dim, inter_dim))
                    if use_ln:
                        layers.append(nn.LayerNorm(inter_dim))
                    layers.append(nn.Mish())
                elif i != num_layers - 1:
                    layers.append(nn.Linear(inter_dim, inter_dim))
                    if use_ln:
                        layers.append(nn.LayerNorm(inter_dim))
                    layers.append(nn.Mish())
                else:
                    layers.append(nn.Linear(inter_dim, out_dim))

                if dropout_p > 0:
                    layers.append(nn.Dropout(p=dropout_p))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        return self.mlp(x)
