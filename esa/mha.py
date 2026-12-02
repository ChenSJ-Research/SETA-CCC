import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.init import xavier_normal_

try:
    from xformers.ops import memory_efficient_attention
    _HAS_XFORMERS = True
except Exception:
    memory_efficient_attention = None
    _HAS_XFORMERS = False

try:
    from torch.nn.attention import sdpa_kernel, SDPBackend
    _HAS_SDPA_CTX = True
except Exception:
    _HAS_SDPA_CTX = False


def _safe_sdpa(Q, K, V, attn_mask, dropout_p, training):
    """Use memory-efficient SDPA, math SDPA, or manual attention in that order."""
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        raise ValueError("Boolean SDPA masks are disabled; use an additive floating mask.")
    dp = float(dropout_p) if training else 0.0

    if _HAS_SDPA_CTX:
        try:
            with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                return F.scaled_dot_product_attention(
                    Q, K, V,
                    attn_mask=attn_mask,
                    dropout_p=dp,
                    is_causal=False,
                )
        except Exception:
            pass

    try:
        if torch.cuda.is_available():
            torch.backends.cuda.sdp_kernel(
                enable_flash=False,
                enable_mem_efficient=True,
                enable_math=True,
            )
        return F.scaled_dot_product_attention(
            Q, K, V,
            attn_mask=attn_mask,
            dropout_p=dp,
            is_causal=False,
        )
    except Exception:
        pass

    d = Q.size(-1)
    scale = d ** -0.5
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale

    if attn_mask is not None:
        scores = scores + attn_mask

    attn = torch.softmax(scores, dim=-1)
    attn = F.dropout(attn, p=float(dropout_p), training=training)
    return torch.matmul(attn, V)


def _to_additive_bias(mask: torch.Tensor, *, dtype, device) -> torch.Tensor:
    """Convert True=blocked boolean masks to additive -inf bias."""
    m = mask.to(device=device)
    if m.dtype == torch.bool:
        m = torch.zeros_like(m, dtype=torch.float32).masked_fill(m, float("-inf"))
        return m.to(dtype=dtype)
    return m.to(dtype=dtype)


def _prepare_attn_bias_for_xformers(adj_mask: torch.Tensor, *, num_heads: int, q: torch.Tensor) -> torch.Tensor:
    """Materialize [B, H, Lq, Lk] bias with a row stride divisible by eight."""
    if adj_mask is None:
        return None

    dtype = q.dtype
    device = q.device
    H = int(num_heads)

    if adj_mask.dim() == 3:
        bias = _to_additive_bias(adj_mask, dtype=dtype, device=device).unsqueeze(1)
    elif adj_mask.dim() == 4:
        bias = _to_additive_bias(adj_mask, dtype=dtype, device=device)
    else:
        raise ValueError(f"adj_mask must be 3D/4D, got shape={tuple(adj_mask.shape)}")

    Bm, Hm, Lq, Lk = bias.shape

    if Hm == 1 and H > 1:
        bias = bias.repeat(1, H, 1, 1)
        Hm = H
    elif Hm != H:
        raise ValueError(f"adj_mask head dim mismatch: got {Hm}, expect {H}")

    if bias.stride(1) == 0 or bias.stride(-1) != 1:
        bias = bias.contiguous()

    # cutlass constraint: attn_bias.stride(-2) % 8 == 0
    Lk_p = ((int(Lk) + 7) // 8) * 8
    if Lk_p != int(Lk):
        pad = bias.new_full((Bm, Hm, Lq, Lk_p), float("-inf"))
        pad[..., :Lk] = bias
        bias = pad[..., :Lk]

    return bias


def _prepare_attn_mask_for_torch(adj_mask: torch.Tensor, *, q: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Keep additive masks: project booleans use True=blocked, unlike SDPA."""
    if adj_mask is None:
        return None
    device = q.device

    if adj_mask.dtype == torch.bool:
        raise ValueError("Boolean SDPA masks are disabled; use the xformers floating-mask configuration.")

    return adj_mask.to(device=device, dtype=q.dtype)


class MAB(nn.Module):
    def __init__(self, dim_Q, dim_K, dim_V, num_heads, dropout_p=0.0, xformers_or_torch_attn="xformers"):
        super().__init__()
        self.xformers_or_torch_attn = str(xformers_or_torch_attn).lower().strip()
        if self.xformers_or_torch_attn != "xformers":
            raise ValueError("Explicit torch attention is disabled; select xformers.")

        self.dim_Q = int(dim_Q)
        self.dim_K = int(dim_K)
        self.dim_V = int(dim_V)

        self.num_heads = int(num_heads)
        self.dropout_p = float(dropout_p)

        self.fc_q = nn.Linear(self.dim_Q, self.dim_V, bias=True)
        self.fc_k = nn.Linear(self.dim_K, self.dim_V, bias=True)
        self.fc_v = nn.Linear(self.dim_K, self.dim_V, bias=True)
        self.fc_o = nn.Linear(self.dim_V, self.dim_V, bias=True)

        xavier_normal_(self.fc_q.weight)
        xavier_normal_(self.fc_k.weight)
        xavier_normal_(self.fc_v.weight)
        xavier_normal_(self.fc_o.weight)

    def forward(self, Q, K, adj_mask=None):
        batch_size = Q.size(0)
        E_total = self.dim_V
        assert E_total % self.num_heads == 0, "Embedding dim is not divisible by num_heads"
        head_dim = E_total // self.num_heads

        Qp = self.fc_q(Q)
        Kp = self.fc_k(K)
        Vp = self.fc_v(K)

        Qh = Qp.view(batch_size, -1, self.num_heads, head_dim)
        Kh = Kp.view(batch_size, -1, self.num_heads, head_dim)
        Vh = Vp.view(batch_size, -1, self.num_heads, head_dim)

        backend = self.xformers_or_torch_attn.lower().strip()

        if backend == "xformers" and _HAS_XFORMERS:
            attn_bias = None
            if adj_mask is not None:
                attn_bias = _prepare_attn_bias_for_xformers(adj_mask, num_heads=self.num_heads, q=Qh)

            try:
                out = memory_efficient_attention(
                    Qh, Kh, Vh,
                    attn_bias=attn_bias,
                    p=self.dropout_p if self.training else 0.0
                )
                self.last_attention_backend = "xformers.memory_efficient_attention"
            except NotImplementedError:
                q = Qh.transpose(1, 2)
                k = Kh.transpose(1, 2)
                v = Vh.transpose(1, 2)
                attn_mask = _prepare_attn_mask_for_torch(adj_mask, q=q, num_heads=self.num_heads)
                out_sdpa = _safe_sdpa(q, k, v, attn_mask, self.dropout_p, self.training)
                self.last_attention_backend = "torch.scaled_dot_product_attention"
                out = out_sdpa.transpose(1, 2)

            out = out.reshape(batch_size, -1, self.num_heads * head_dim)

        else:
            if backend != "xformers":
                raise ValueError("Explicit torch attention is disabled; select xformers.")
            q = Qh.transpose(1, 2)
            k = Kh.transpose(1, 2)
            v = Vh.transpose(1, 2)
            attn_mask = _prepare_attn_mask_for_torch(adj_mask, q=q, num_heads=self.num_heads)
            out = _safe_sdpa(q, k, v, attn_mask, self.dropout_p, self.training)
            self.last_attention_backend = "torch.scaled_dot_product_attention"
            out = out.transpose(1, 2).reshape(batch_size, -1, self.num_heads * head_dim)

        out = out + F.mish(self.fc_o(out))
        return out


class SAB(nn.Module):
    def __init__(self, dim_in, dim_out, num_heads, dropout, xformers_or_torch_attn):
        super().__init__()
        self.mab = MAB(dim_in, dim_in, dim_out, num_heads, dropout_p=dropout, xformers_or_torch_attn=xformers_or_torch_attn)

    def forward(self, X, adj_mask=None):
        return self.mab(X, X, adj_mask=adj_mask)


class PMA(nn.Module):
    def __init__(self, dim, num_heads, num_seeds, dropout, xformers_or_torch_attn):
        super().__init__()
        self.S = nn.Parameter(torch.Tensor(1, int(num_seeds), int(dim)))
        nn.init.xavier_normal_(self.S)
        self.mab = MAB(dim, dim, dim, num_heads, dropout_p=dropout, xformers_or_torch_attn=xformers_or_torch_attn)

    def forward(self, X, adj_mask=None):
        cross_mask = None
        if adj_mask is not None:
            K_seeds = self.S.size(1)
            E_edges = X.size(1)

            # Accept cross masks only (seed->edge). Ignore square edge-edge masks.
            if adj_mask.dim() == 3 and adj_mask.size(-2) == K_seeds and adj_mask.size(-1) == E_edges:
                cross_mask = adj_mask
            elif adj_mask.dim() == 4 and adj_mask.size(-2) == K_seeds and adj_mask.size(-1) == E_edges:
                cross_mask = adj_mask
            else:
                cross_mask = None

        Srep = self.S.repeat(X.size(0), 1, 1)
        return self.mab(Srep, X, adj_mask=cross_mask)
