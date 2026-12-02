from torch import nn


class LN(nn.Module):
    def __init__(self, hidden_dim, num_elements=None):
        super(LN, self).__init__()

        self.ln = nn.LayerNorm(hidden_dim, eps=1e-8)

    def forward(self, x):
        return self.ln(x)
