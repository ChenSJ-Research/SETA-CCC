"""ESA attention with xformers and automatic PyTorch SDPA fallback."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.init import xavier_normal_

# xformers is optional; handle import gracefully
try:
    from xformers.ops import memory_efficient_attention
    _HAS_XFORMERS = True
except Exception:
    memory_efficient_attention = None
    _HAS_XFORMERS = False

# ---- SDPA backend selection: prefer EFFICIENT_ATTENTION then MATH; else manual fallback ----
try:
    from torch.nn.attention import sdpa_kernel, SDPBackend  # torch>=2.1
    _HAS_SDPA_CTX = True
except Exception:
    _HAS_SDPA_CTX = False


def _safe_sdpa(Q, K, V, attn_mask, dropout_p, training):
    """
    Safe SDPA:
      1) Prefer official memory-efficient; fallback to math
      2) If sdpa_kernel context not available, enable mem/math backend if possible
      3) Last resort: manual matmul attention (additive floating masks only)
    Q,K,V expected shape: [B, H, Lq, D], [B, H, Lk, D], [B, H, Lk, D]
    attn_mask broadcastable to [B, H, Lq, Lk]
    """
    if attn_mask is not None and attn_mask.dtype == torch.bool:
        raise ValueError("Boolean SDPA masks are disabled; use an additive floating mask.")
    dp = float(dropout_p) if training else 0.0

    # Try SDPA with backend context when available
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

    # Older torch: try enabling mem_efficient + math and call SDPA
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

    # Manual fallback
    d = Q.size(-1)
    scale = d ** -0.5
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale  # [B,H,Lq,Lk]

    if attn_mask is not None:
        scores = scores + attn_mask

    attn = torch.softmax(scores, dim=-1)
    attn = F.dropout(attn, p=float(dropout_p), training=training)
    return torch.matmul(attn, V)  # [B,H,Lq,D]


def _to_additive_bias(mask: torch.Tensor, *, dtype, device) -> torch.Tensor:
    """
    Convert a bool or additive mask into additive float bias:
      - bool: True means masked -> -inf, False -> 0
      - float: used as-is (assumed already additive, e.g., 0 / -inf)
    """
    m = mask.to(device=device)
    if m.dtype == torch.bool:
        # True => masked => -inf ; False => 0
        m = torch.zeros_like(m, dtype=torch.float32).masked_fill(m, float("-inf"))
        return m.to(dtype=dtype)
    return m.to(dtype=dtype)


def _prepare_attn_bias_for_xformers(adj_mask: torch.Tensor, *, num_heads: int, q: torch.Tensor) -> torch.Tensor:
    """
    Prepare attn_bias for xformers memory_efficient_attention.

    Input adj_mask allowed shapes:
      - [B, Lq, Lk]
      - [B, 1, Lq, Lk]
      - [B, H, Lq, Lk]

    Output:
      - additive bias float tensor [B, H, Lq, Lk]
      - materialized (no expand stride=0)
      - stride(-2) aligned to multiple-of-8 via padding trick (cutlass requirement)
    """
    if adj_mask is None:
        return None

    dtype = q.dtype
    device = q.device
    H = int(num_heads)

    # Convert to additive bias, keep original dimensionality first
    if adj_mask.dim() == 3:
        # [B, Lq, Lk] -> [B, 1, Lq, Lk]
        bias = _to_additive_bias(adj_mask, dtype=dtype, device=device).unsqueeze(1)
    elif adj_mask.dim() == 4:
        bias = _to_additive_bias(adj_mask, dtype=dtype, device=device)
    else:
        raise ValueError(f"adj_mask must be 3D/4D, got shape={tuple(adj_mask.shape)}")

    Bm, Hm, Lq, Lk = bias.shape

    # Materialize head dimension with repeat (not expand)
    if Hm == 1 and H > 1:
        bias = bias.repeat(1, H, 1, 1)
        Hm = H
    elif Hm != H:
        raise ValueError(f"adj_mask head dim mismatch: got {Hm}, expect {H}")

    # Ensure a real tensor (avoid any upstream expand artifacts)
    if bias.stride(1) == 0 or bias.stride(-1) != 1:
        bias = bias.contiguous()

    # cutlass constraint: attn_bias.stride(-2) % 8 == 0
    # stride(-2) is the underlying row stride (columns in storage). Make it a multiple of 8.
    Lk_p = ((int(Lk) + 7) // 8) * 8
    if Lk_p != int(Lk):
        pad = bias.new_full((Bm, Hm, Lq, Lk_p), float("-inf"))
        pad[..., :Lk] = bias
        bias = pad[..., :Lk]  # shape stays [B,H,Lq,Lk], but stride(-2)=Lk_p

    return bias


def _prepare_attn_mask_for_torch(adj_mask: torch.Tensor, *, q: torch.Tensor, num_heads: int) -> torch.Tensor:
    """Prepare an additive mask for automatic SDPA fallback.

    Project boolean masks use True=blocked, whereas SDPA uses True=allowed.
    The fallback retains additive floating-point masks.
    """
    if adj_mask is None:
        return None
    device = q.device

    if adj_mask.dtype == torch.bool:
        raise ValueError("Boolean SDPA masks are disabled; use the xformers floating-mask configuration.")

    # additive bias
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
        """
        Q: [B, Lq, dim_Q]
        K: [B, Lk, dim_K]
        adj_mask:
          - self-attn: [B, L, L] or [B,1,L,L] or [B,H,L,L]
          - cross-attn: [B, Lq, Lk] or [B,1,Lq,Lk] or [B,H,Lq,Lk]
        """
        batch_size = Q.size(0)
        E_total = self.dim_V
        assert E_total % self.num_heads == 0, "Embedding dim is not divisible by num_heads"
        head_dim = E_total // self.num_heads

        # Project
        Qp = self.fc_q(Q)
        Kp = self.fc_k(K)
        Vp = self.fc_v(K)

        # Reshape to heads
        # xformers expects [B, L, H, D]
        Qh = Qp.view(batch_size, -1, self.num_heads, head_dim)
        Kh = Kp.view(batch_size, -1, self.num_heads, head_dim)
        Vh = Vp.view(batch_size, -1, self.num_heads, head_dim)

        # Attention backend.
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
                )  # [B, Lq, H, D]
                self.last_attention_backend = "xformers.memory_efficient_attention"
            except NotImplementedError:
                # Fallback to torch SDPA if xformers cannot dispatch
                q = Qh.transpose(1, 2)  # [B,H,Lq,D]
                k = Kh.transpose(1, 2)  # [B,H,Lk,D]
                v = Vh.transpose(1, 2)  # [B,H,Lk,D]
                attn_mask = _prepare_attn_mask_for_torch(adj_mask, q=q, num_heads=self.num_heads)
                out_sdpa = _safe_sdpa(q, k, v, attn_mask, self.dropout_p, self.training)  # [B,H,Lq,D]
                self.last_attention_backend = "torch.scaled_dot_product_attention"
                out = out_sdpa.transpose(1, 2)  # [B,Lq,H,D]

            out = out.reshape(batch_size, -1, self.num_heads * head_dim)  # [B,Lq,dim_V]

        else:
            # xformers may be unavailable; preserve the floating-mask fallback.
            if backend != "xformers":
                raise ValueError("Explicit torch attention is disabled; select xformers.")
            q = Qh.transpose(1, 2)
            k = Kh.transpose(1, 2)
            v = Vh.transpose(1, 2)
            attn_mask = _prepare_attn_mask_for_torch(adj_mask, q=q, num_heads=self.num_heads)
            out = _safe_sdpa(q, k, v, attn_mask, self.dropout_p, self.training)
            self.last_attention_backend = "torch.scaled_dot_product_attention"
            out = out.transpose(1, 2).reshape(batch_size, -1, self.num_heads * head_dim)

        # Output projection + residual-style nonlinearity (keep your original behavior)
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
        """
        Pooling uses MultiHead(S, Z, Z).
        Typically NO edge-edge mask here.
        If you pass a cross-mask, it must match [B,K_seeds,E_edges] or [B,1,K_seeds,E_edges] (or with head dim).
        """
        cross_mask = None
        if adj_mask is not None:
            K_seeds = self.S.size(1)
            E_edges = X.size(1)

            # Accept cross masks only (seed->edge). Ignore square edge-edge masks.
            if adj_mask.dim() == 3 and adj_mask.size(-2) == K_seeds and adj_mask.size(-1) == E_edges:
                cross_mask = adj_mask  # [B,K,E]
            elif adj_mask.dim() == 4 and adj_mask.size(-2) == K_seeds and adj_mask.size(-1) == E_edges:
                cross_mask = adj_mask  # [B,?,K,E]
            else:
                cross_mask = None

        Srep = self.S.repeat(X.size(0), 1, 1)  # [B,K,dim]
        return self.mab(Srep, X, adj_mask=cross_mask)
