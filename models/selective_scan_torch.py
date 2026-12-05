"""Pure-PyTorch selective scan (no CUDA extension required).

Implements the same interface as mamba_ssm.ops.selective_scan_interface.selective_scan_fn,
with a chunked parallel scan so it stays usable on a single consumer GPU.

    x_t = a_t * x_{t-1} + c_t
    y_t = <C_t, x_t> + D * u_t

The scan is split into chunks; within a chunk the recurrence is solved with a
cumulative product, and the per-chunk affine maps (P, Q) are composed with a
log-depth Hillis-Steele scan, so no Python loop runs over sequence positions.
"""

import torch
import torch.nn.functional as F


def _expand_groups(x, d):
    """(b, g, n, l) or (b, n, l) -> (b, d, n, l)."""
    if x.dim() == 3:
        return x.unsqueeze(1).expand(-1, d, -1, -1)
    b, g, n, l = x.shape
    if g == d:
        return x
    return x.repeat_interleave(d // g, dim=1)


def _chunk_scan(a, c, chunk=8, budget=20.0):
    """a, c: (b, d, L, n) -> x: (b, d, L, n), with x_t = a_t x_{t-1} + c_t.

    The within-chunk solution divides by a cumulative product, so the chunk length
    is chosen to keep the exponent inside float32 range: |sum log a| <= budget.
    """
    b, d, L, n = a.shape
    loga = torch.log(a.clamp_min(1e-30))

    if chunk is None:
        worst = torch.nan_to_num((-loga).amax(), nan=1.0, posinf=1.0).clamp_min(1e-6)
        chunk = int(torch.clamp(budget / worst, min=1, max=64).item())

    pad = (-L) % chunk
    if pad:
        a = F.pad(a, (0, 0, 0, pad), value=1.0)
        c = F.pad(c, (0, 0, 0, pad), value=0.0)
        loga = F.pad(loga, (0, 0, 0, pad), value=0.0)
    Lp = L + pad
    nc = Lp // chunk

    a = a.view(b, d, nc, chunk, n)
    c = c.view(b, d, nc, chunk, n)
    loga = loga.view(b, d, nc, chunk, n)

    cum = torch.cumsum(loga, dim=3)          # (b, d, nc, chunk, n)
    ac = torch.exp(cum)                       # cumulative product, <= 1
    ratio = c * torch.exp(torch.clamp(-cum, max=30.0))
    local = torch.cumsum(ratio, dim=3) * ac   # zero-initial-state solution

    P = ac[..., -1, :]                        # (b, d, nc, n)
    Q = local[..., -1, :]

    Pin, Qin = P, Q
    shift = 1
    while shift < nc:
        Ps = F.pad(Pin, (0, 0, shift, 0), value=1.0)[:, :, :nc]
        Qs = F.pad(Qin, (0, 0, shift, 0), value=0.0)[:, :, :nc]
        Qin = Qin + Pin * Qs
        Pin = Pin * Ps
        shift *= 2

    x_in = F.pad(Qin[:, :, :-1], (0, 0, 1, 0), value=0.0)   # exclusive prefix
    x = local + ac * x_in.unsqueeze(3)
    return x.reshape(b, d, Lp, n)[:, :, :L, :]


def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                      delta_softplus=False, return_last_state=False, chunk=8):
    b, d, L = u.shape
    n = A.shape[1]
    dtype_in = u.dtype

    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    # a single non-finite delta would poison the whole scan
    delta = torch.nan_to_num(delta, nan=0.0, posinf=20.0, neginf=0.0).clamp_(0.0, 5.0)

    if B.dim() == 3:
        B = B.unsqueeze(1)
        C = C.unsqueeze(1)
    g = B.shape[1]
    rep = d // g

    if d % g != 0:
        raise ValueError(f"channel count {d} not divisible by groups {g}")
    rep = d // g

    # Run one group at a time: the scan is independent across channels, and this
    # avoids materialising (b, d, n, L) copies of the broadcast B/C tensors.
    outs = []
    for gi in range(g):
        sl = slice(gi * rep, (gi + 1) * rep)
        dg = delta[:, sl]
        ug = u[:, sl]
        Bg = B[:, gi].transpose(1, 2).unsqueeze(1)   # (b, 1, L, n)
        Cg = C[:, gi].transpose(1, 2).unsqueeze(1)

        dA = torch.exp(dg.unsqueeze(-1) * A[sl].view(1, rep, 1, n))
        dBu = dg.unsqueeze(-1) * Bg * ug.unsqueeze(-1)
        xs = _chunk_scan(dA, dBu, chunk=chunk)
        outs.append((xs * Cg).sum(-1))
    y = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]
    x = xs

    if D is not None:
        y = y + D.view(1, d, 1) * u
    if z is not None:
        y = y * F.silu(z.float())
    y = y.to(dtype_in)
    if return_last_state:
        return y, x[:, :, -1, :]
    return y


def selective_scan_ref(u, delta, A, B, C, D=None, z=None, delta_bias=None,
                       delta_softplus=False, return_last_state=False):
    """Naive reference used to validate the chunked implementation."""
    b, d, L = u.shape
    n = A.shape[1]
    dtype_in = u.dtype

    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        delta = delta + delta_bias[..., None].float()
    if delta_softplus:
        delta = F.softplus(delta)
    # a single non-finite delta would poison the whole scan
    delta = torch.nan_to_num(delta, nan=0.0, posinf=20.0, neginf=0.0).clamp_(0.0, 5.0)

    Bx = _expand_groups(B.float(), d)
    Cx = _expand_groups(C.float(), d)

    x = u.new_zeros((b, d, n))
    ys = []
    for t in range(L):
        dt = delta[:, :, t]                    # (b, d)
        a = torch.exp(dt.unsqueeze(-1) * A.view(1, d, n))
        bx = Bx[:, :, :, t]                    # (b, d, n)
        cx = Cx[:, :, :, t]
        x = a * x + dt.unsqueeze(-1) * bx * u[:, :, t].unsqueeze(-1)
        ys.append((x * cx).sum(-1))
    y = torch.stack(ys, dim=-1)
    if D is not None:
        y = y + D.view(1, d, 1) * u
    if z is not None:
        y = y * F.silu(z.float())
    y = y.to(dtype_in)
    if return_last_state:
        return y, x
    return y
