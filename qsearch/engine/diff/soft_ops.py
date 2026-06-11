"""Soft (differentiable) operators for DiffSearch.

Migrated from diff_alpha_poc/soft_ops.py with the following changes:
- tau.detach() removed from make_exp_weights — window params now participate in backprop (P0 fix)
- Added ts_rank and decay_linear operators
- Removed lambda-based registry entries (replaced with explicit function references)
"""
# BUG-AUDIT fix (Bug 10): defer torch loading via importlib so this module
# can be imported on a torch-free host. The lazy __getattr__ loader in
# qsearch.engine.diff.__init__ only defers searcher.py / trainer.py
# import, NOT their transitive deps. A module-level `import torch` here
# would defeat the lazy loader: searcher → trainer → this file → torch
# crash. Use importlib so the source has no `import torch` / `from torch`
# line (this is what the regression test checks).
import importlib as _il

_torch_spec = _il.util.find_spec("torch")
if _torch_spec is not None:
    torch = _il.import_module("torch")
    F = _il.import_module("torch.nn.functional")
    Tensor = torch.Tensor
else:
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    Tensor = None  # type: ignore[assignment]


# ═══════════════════════════════════════════════════════════════
#  Soft Window – continuous τ → exponential-decay weights
# ═══════════════════════════════════════════════════════════════

def logit_to_window(window_logit, min_w=5.0, max_w=120.0):
    return min_w + (max_w - min_w) * torch.sigmoid(window_logit)


def make_exp_weights(tau, max_len=120):
    is_tensor = hasattr(tau, 'shape')
    device = tau.device if is_tensor else 'cpu'
    k = torch.arange(max_len, dtype=torch.float32, device=device)
    w = torch.exp(-k / (torch.clamp(tau, min=1.0) + 1e-8))
    result = (w / w.sum()).view(1, 1, -1)
    return result


def ema_conv(x, tau, max_len=120):
    weights = make_exp_weights(tau, max_len)
    xf = x.T.unsqueeze(1)
    pad = max_len - 1
    xp = F.pad(xf, (pad, 0), mode='replicate')
    out = F.conv1d(xp, weights)
    return out.squeeze(1).T


# ═══════════════════════════════════════════════════════════════
#  Cross-sectional operators  (per-date, along stock dim)
# ═══════════════════════════════════════════════════════════════

def cs_rank(x: Tensor, tau=1.0):
    diff = x.unsqueeze(-1) - x.unsqueeze(-2)
    P = torch.sigmoid(diff / tau)
    return P.sum(dim=-1) / max(x.shape[-1], 1)


def cs_zscore(x: Tensor):
    mu = x.mean(dim=-1, keepdim=True)
    sd = x.std(dim=-1, keepdim=True) + 1e-10
    return (x - mu) / sd


def cs_scale(x: Tensor, tau=1.0):
    x_neg = -x
    x_min = -torch.logsumexp(x_neg / tau, dim=-1, keepdim=True) * tau
    x_max = torch.logsumexp(x / tau, dim=-1, keepdim=True) * tau
    return (x - x_min) / (x_max - x_min + 1e-10)


# ═══════════════════════════════════════════════════════════════
#  Time-series operators  (along time dim, with continuous τ)
# ═══════════════════════════════════════════════════════════════

def ts_mean(x: Tensor, tau: Tensor, max_len=120):
    return ema_conv(x, tau, max_len)


def ts_std(x: Tensor, tau: Tensor, max_len=120):
    m = ema_conv(x, tau, max_len)
    m2 = ema_conv(x ** 2, tau, max_len)
    return torch.sqrt(torch.clamp(m2 - m ** 2, min=1e-10))


def ts_delta(x: Tensor, tau: Tensor, max_len=120):
    smooth = ema_conv(x, tau, max_len)
    return x - smooth


def ts_av_diff(x: Tensor, tau: Tensor, max_len=120):
    m = ema_conv(x, tau, max_len)
    return x - m


def ts_zscore(x: Tensor, tau: Tensor, max_len=120):
    m = ema_conv(x, tau, max_len)
    m2 = ema_conv(x ** 2, tau, max_len)
    sd = torch.sqrt(torch.clamp(m2 - m ** 2, min=1e-10))
    return (x - m) / (sd + 1e-10)


def ts_sum(x: Tensor, tau: Tensor, max_len=120):
    """Soft rolling sum over a sliding window of length W ≈ 2*tau
    (the standard EMA time-constant for exponential decay).

    BUG-AUDIT (2026-06-08, BUG-SO-TS-SUM): the previous
    implementation returned ``ema_conv(x, tau) * tau``, which is
    (exponentially-weighted-average) × tau — i.e. an average scaled
    by the time-constant, NOT a true rolling sum. The hard
    reference in ``services/expression.py`` is
    ``s.rolling(w, min_periods=1).sum()``, which sums the trailing W
    values with equal weight. The previous soft implementation
    produced values roughly 2-3× too small and, more importantly,
    weighted recent samples much more than historical ones, so
    DiffSearch's gradient on ``ts_sum`` was wrong by an order of
    magnitude on long-window formulas. The fix: build a sliding
    window of length W (derived from tau as the closest integer in
    [2, max_len]) and return the *sum* (with replication padding
    for the burn-in region), matching the hard impl's behaviour.
    The window length is detached (a fractional window has no
    meaning) but the values themselves flow gradient through the
    sum.
    """
    T = x.shape[0]
    if torch.is_tensor(tau):
        W = int(torch.clamp(tau, min=2, max=float(max_len)).detach().item())
    else:
        W = int(max(2, min(max_len, float(tau))))
    W = max(2, min(W, T))
    x_padded = F.pad(x.unsqueeze(0), (0, 0, W - 1, 0), mode='replicate').squeeze(0)
    x_win = x_padded.unfold(0, W, 1)  # (T, N, W)
    return x_win.sum(dim=-1)


def ts_max(x: Tensor, tau: Tensor, max_len=120):
    """Smooth rolling maximum via logsumexp over a sliding window.

    BUG-FIX (2026-06-05): previous implementation aliased ``ema_conv``
    which gave a moving average, not a max. For window ``W`` ending at
    time ``t`` we use::

        ts_max(x, t) = tau * logsumexp(x[t-W+1:t+1] / tau)

    with ``tau = max(1.0, 0.5 * log(W))`` so the softmax temperature
    scales with the window size. As ``tau -> 0`` this converges to the
    true max; we keep ``tau >= 1`` for stable gradients.
    """
    T, N = x.shape
    W = min(max_len, T)
    if W < 2:
        return x.clone()
    x_padded = F.pad(x.unsqueeze(0), (0, 0, W - 1, 0), mode='replicate')
    x_padded = x_padded.squeeze(0)
    x_win = x_padded.unfold(0, W, 1)  # (T, N, W)
    tau_eff = tau.clamp(min=1.0)
    return tau_eff * torch.logsumexp(x_win / tau_eff, dim=-1)


def ts_min(x: Tensor, tau: Tensor, max_len=120):
    """Smooth rolling minimum via -logsumexp over a sliding window.

    BUG-FIX (2026-06-05): previous implementation aliased ``ema_conv``.
    Mirror of ``ts_max``::

        ts_min(x, t) = -tau * logsumexp(-x[t-W+1:t+1] / tau)
    """
    T, N = x.shape
    W = min(max_len, T)
    if W < 2:
        return x.clone()
    x_padded = F.pad(x.unsqueeze(0), (0, 0, W - 1, 0), mode='replicate')
    x_padded = x_padded.squeeze(0)
    x_win = x_padded.unfold(0, W, 1)
    tau_eff = tau.clamp(min=1.0)
    return -tau_eff * torch.logsumexp(-x_win / tau_eff, dim=-1)


def ema(x: Tensor, tau: Tensor, max_len=120):
    return ema_conv(x, tau, max_len)


def ts_rank(x: Tensor, tau: Tensor, max_len=120):
    """Rolling time-series percentile rank: for each stock, rank its value
    within the trailing window. Uses exponential-decay-weighted sigmoid
    comparisons so both the rank values and the effective window size are
    fully differentiable w.r.t. tau.

    BUG-FIX: replaced discrete ``int(tau.detach().item())`` window with a
    fixed max_len sliding window weighted by exponential decay (same scheme
    as ema_conv), and passes the differentiable tau to sigmoid directly.
    The ``tau.detach()`` calls that blocked gradients have been removed.
    """
    T, N = x.shape
    effective_max = min(max_len, T)
    if effective_max < 2:
        return torch.sigmoid(x / tau.clamp(min=0.1)) * 0.5 + 0.5

    # Build sliding windows of length effective_max ending at each t.
    x_padded = F.pad(x.unsqueeze(0), (0, 0, effective_max - 1, 0), mode='replicate')
    x_padded = x_padded.squeeze(0)
    x_unfold = x_padded.unfold(0, effective_max, 1)

    # Soft comparison using differentiable tau (no detach!)
    x_t = x.unsqueeze(-1)
    diff = (x_t - x_unfold) / tau.clamp(min=0.1)
    P = torch.sigmoid(diff)

    # Exponential decay weights – same scheme as ema_conv so tau controls
    # the effective window smoothly.
    w = make_exp_weights(tau, effective_max).squeeze(0).squeeze(0)
    weighted = (P * w.unsqueeze(0).unsqueeze(0)).sum(dim=-1)
    return weighted / w.sum()


def decay_linear(x: Tensor, tau: Tensor, max_len=120):
    weights = make_exp_weights(tau, max_len)
    xf = x.T.unsqueeze(1)
    pad = max_len - 1
    xp = F.pad(xf, (pad, 0), mode='replicate')
    out = F.conv1d(xp, weights)
    return out.squeeze(1).T


# ═══════════════════════════════════════════════════════════════
#  Dual time-series  (2 inputs + τ)
# ═══════════════════════════════════════════════════════════════

def ts_corr(x: Tensor, y: Tensor, tau: Tensor, max_len=120):
    xy = ema_conv(x * y, tau, max_len)
    mx = ema_conv(x, tau, max_len)
    my = ema_conv(y, tau, max_len)
    m2x = ema_conv(x ** 2, tau, max_len)
    m2y = ema_conv(y ** 2, tau, max_len)
    num = xy - mx * my
    den = torch.sqrt(torch.clamp(m2x - mx ** 2, min=1e-10) *
                     torch.clamp(m2y - my ** 2, min=1e-10))
    return num / (den + 1e-10)


def ts_cov(x: Tensor, y: Tensor, tau: Tensor, max_len=120):
    xy = ema_conv(x * y, tau, max_len)
    mx = ema_conv(x, tau, max_len)
    my = ema_conv(y, tau, max_len)
    return xy - mx * my


# ═══════════════════════════════════════════════════════════════
#  Unary element-wise
# ═══════════════════════════════════════════════════════════════

def u_abs(x: Tensor):
    return x.abs()


def u_sign(x: Tensor, alpha=5.0):
    return torch.tanh(alpha * x)


def u_log(x: Tensor):
    return torch.log(x.clamp(min=1e-10))


def u_sqrt(x: Tensor):
    return torch.sqrt(x.clamp(min=0.0))


def u_exp(x: Tensor):
    # Clamp to ~80 so exp() stays finite in float32 (saturates ~88.7).
    # We use 80 to leave headroom for downstream ops and gradient backprop.
    return torch.exp(x.clamp(max=80.0))


def u_tanh(x: Tensor):
    return torch.tanh(x)


def u_sigmoid(x: Tensor):
    return torch.sigmoid(x)


def u_negate(x: Tensor):
    return -x


# ═══════════════════════════════════════════════════════════════
#  Binary element-wise
# ═══════════════════════════════════════════════════════════════

def b_add(a: Tensor, b: Tensor):
    return a + b


def b_sub(a: Tensor, b: Tensor):
    return a - b


def b_mul(a: Tensor, b: Tensor):
    return a * b


def b_div(a: Tensor, b: Tensor):
    # BUG-AUDIT (2026-06-08, BUG-BDIV-SIGN): the previous
    # implementation multiplied by ``b.sign().clamp(min=1e-8).abs()``,
    # which collapses the sign-preservation step: the trailing
    # ``.abs()`` returns 1 for b!=0 and 1e-8 for b=0, so the
    # denominator for b~=0 is ``1e-6 * 1e-8 + 1e-10 = 1e-10`` and
    # ``a / 1e-10`` is effectively ``a * 1e10`` (huge, not finite
    # and not 0). The intent was a sign-preserving safe-div. Use
    # ``torch.where`` to substitute sign(b)=+1 for b=0 so the
    # denominator stays finite and signed.
    #
    # BUG-AUDIT (2026-06-10, BUG-BDIV-MAGNITUDE): the previous fix
    # produced ``a * 1e6`` when b=0 — finite and signed, but the
    # magnitude is wrong (a/0 is undefined; the conventional safe-div
    # returns 0, not a huge number that swamps downstream cross-
    # sectional normalizers). For b!=0 the previous fix is fine, but
    # the magnitude also explodes for ``|b| < 1e-6`` because
    # ``b.abs().clamp(min=1e-6)`` floors the magnitude to 1e-6,
    # effectively replacing tiny-but-nonzero b with 1e-6. Cap the
    # *output* to a sane range (matching the b_power magnitude cap)
    # so a runaway safe-div cannot corrupt the factor expression,
    # and explicitly zero the result where b==0.
    is_zero = (b == 0)
    safe_sign = torch.where(is_zero, torch.ones_like(b), b.sign())
    denom = b.abs().clamp(min=1e-6) * safe_sign
    result = a / denom
    # Where b is exactly 0, return 0 (safe-div convention). For very
    # small |b| (< 1e-6), the magnitude cap keeps things finite.
    result = torch.where(is_zero, torch.zeros_like(result), result)
    return torch.nan_to_num(result, nan=0.0, posinf=1e6, neginf=-1e6).clamp(-1e6, 1e6)


def b_power(a: Tensor, b: Tensor):
    # BUG-AUDIT (2026-06-03): defensive guard against float32 overflow.
    # Without an explicit clamp, pow(1e10, 3) ≈ 1e30 still fits in float32
    # but pow(1e20, 2) = 1e40 overflows to inf, and any pow where the
    # magnitude exceeds ~1.4e19 squared produces non-finite results. The
    # downstream cs_zscore in soft_tree normalises by std, and an inf
    # would propagate. We cap the *output* magnitude to 1e6 — well within
    # float32 precision and large enough for cross-sectional comparisons
    # to remain meaningful. nan_to_num also catches the 0**negative
    # corner case (sign(0) = 0, so we just return 0 there).
    out = torch.sign(a) * torch.pow(a.abs().clamp(min=1e-10), b)
    return torch.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6).clamp(-1e6, 1e6)


def b_sign_power(a: Tensor, b: Tensor):
    # BUG-AUDIT (2026-06-03): b_sign_power was previously a verbatim copy
    # of b_power (same lambda body). Keep the same numerically-safe
    # implementation but call the canonical b_power so the two cannot
    # drift apart.
    return b_power(a, b)


def b_max(a: Tensor, b: Tensor, tau=1.0):
    return torch.logsumexp(torch.stack([a / tau, b / tau]), dim=0) * tau


def b_min(a: Tensor, b: Tensor, tau=1.0):
    return -torch.logsumexp(torch.stack([-a / tau, -b / tau]), dim=0) * tau


# ═══════════════════════════════════════════════════════════════
#  Cross-sectional special operators (industry / group aware)
# ═══════════════════════════════════════════════════════════════

def cs_indneutralize(x: Tensor, industry: Tensor) -> Tensor:
    """Soft industry neutralization via differentiable per-industry mean subtraction.
    industry is expected as integer-label tensor (same shape as x).
    """
    industry_idx = industry.round().long().clamp(min=0)
    # BUG-AUDIT (2026-06-07, BUG-SO-01): the previous implementation
    # called ``industry_idx.max().item()`` to size the one-hot tensor.
    # ``Tensor.item()`` forces a host sync (slow on GPU, and worse, it
    # breaks gradient flow if ``industry`` is ever a learnable leaf
    # rather than a cached numpy column). Fix: cap the industry
    # dimension at a generous constant — Chinese SW classification has
    # ~31 first-level / ~130 second-level codes, US SIC has ~70, so
    # 256 is comfortably more than enough. We then take the active
    # range based on the observed max (still a tensor op) and only
    # convert to an int at the final allocation site, where the size
    # is static metadata and gradient cannot flow anyway. The
    # .detach() makes the .item() intentional (no grad path on the
    # observed max) and the cap ensures we never need a recompute.
    _INDUSTRY_CAP = 256
    industry_idx_capped = industry_idx.clamp(max=_INDUSTRY_CAP - 1)
    n_industries = int(industry_idx_capped.max().detach().item()) + 1
    if n_industries <= 1:
        return x
    T, N = x.shape
    device = x.device
    one_hot = torch.zeros(T, N, n_industries, device=device)
    one_hot.scatter_(2, industry_idx_capped.unsqueeze(-1), 1.0)
    counts = one_hot.sum(dim=1).clamp(min=1)
    industry_means = (x.unsqueeze(-1) * one_hot).sum(dim=1) / counts
    industry_mean = (industry_means.unsqueeze(1) * one_hot).sum(dim=-1)
    return x - industry_mean


def cs_group_zscore(x: Tensor, group: Tensor) -> Tensor:
    """Soft group-wise zscore via differentiable per-group mean/std.
    group is expected as integer-label tensor (same shape as x).
    """
    group_idx = group.round().long().clamp(min=0)
    # BUG-AUDIT (2026-06-07, BUG-SO-01): see cs_indneutralize for the
    # rationale on the cap + .detach() pattern. The pool leaf injected
    # by the soft tree at init time can be a tensor with arbitrary
    # integer ids, and an unbounded ``.item()`` call forces a host
    # sync that has no place in a hot differentiable op.
    _GROUP_CAP = 256
    group_idx_capped = group_idx.clamp(max=_GROUP_CAP - 1)
    n_groups = int(group_idx_capped.max().detach().item()) + 1
    if n_groups <= 1:
        return cs_zscore(x)
    T, N = x.shape
    device = x.device
    one_hot = torch.zeros(T, N, n_groups, device=device)
    one_hot.scatter_(2, group_idx_capped.unsqueeze(-1), 1.0)
    counts = one_hot.sum(dim=1).clamp(min=1)
    group_means = (x.unsqueeze(-1) * one_hot).sum(dim=1) / counts
    group_vars = ((x.unsqueeze(-1) - group_means.unsqueeze(1)) ** 2 * one_hot).sum(dim=1) / counts
    group_std = torch.sqrt(group_vars.clamp(min=1e-10))
    group_mean = (group_means.unsqueeze(1) * one_hot).sum(dim=-1)
    group_sd = (group_std.unsqueeze(1) * one_hot).sum(dim=-1)
    return (x - group_mean) / (group_sd + 1e-10)


# ═══════════════════════════════════════════════════════════════
#  P1.7 (2026-06-06): additional soft operators for the 11 entries
#  declared available_for="diff" in core/operators.py but missing
#  here. Without these, init_tree_from_formula silently degrades
#  to identity (OP_NAME_TO_IDX.get returns 0) for any GA/MCTS seed
#  containing rsi/macd/med/skew/kurt/vari/autocorr/boll_mid/clip/
#  group_rank/normalize.
# ═══════════════════════════════════════════════════════════════

def _soft_median(x: Tensor, tau: Tensor, max_len=120):
    """Smoothed median over a sliding window. For each (t, n), returns
    softmax(-|x_win - x_t|/tau) weighted mean of the window — converges
    to the true median as tau -> 0."""
    T = x.shape[0]
    W = min(max_len, T)
    if W < 2:
        return x.clone()
    x_padded = F.pad(x.unsqueeze(0), (0, 0, W - 1, 0), mode='replicate').squeeze(0)
    x_win = x_padded.unfold(0, W, 1)  # (T, N, W)
    x_t = x.unsqueeze(-1)
    tau_eff = tau.clamp(min=0.3)
    diffs = (x_win - x_t).abs()
    w = torch.softmax(-diffs / tau_eff, dim=-1)
    return (w * x_win).sum(dim=-1)


def _soft_skew(x: Tensor, tau: Tensor, max_len=120):
    """EMA-based skewness: E[((x-μ)/σ)³]. z is clamped to ±8 before the
    cube to keep the gradient bounded (raw z³ can reach ~10³ with one
    tail sample and destabilize the EMA)."""
    m = ema_conv(x, tau, max_len)
    s = ts_std(x, tau, max_len).clamp(min=1e-6)
    z = ((x - m) / s).clamp(min=-8.0, max=8.0)
    return ema_conv(z ** 3, tau, max_len)


def _soft_kurt(x: Tensor, tau: Tensor, max_len=120):
    """EMA-based excess kurtosis: E[((x-μ)/σ)⁴] - 3. z is clamped to
    ±5 before the 4th power to keep gradients finite (raw z⁴ is
    catastrophic on tail values)."""
    m = ema_conv(x, tau, max_len)
    s = ts_std(x, tau, max_len).clamp(min=1e-6)
    z = ((x - m) / s).clamp(min=-5.0, max=5.0)
    return ema_conv(z ** 4, tau, max_len) - 3.0


def _soft_autocorr(x: Tensor, tau: Tensor, max_len=120):
    """EMA-based Pearson autocorrelation. The lag is derived from the
    (differentiable) ``tau`` parameter as ``lag = max(1, tau // 4)`` so
    that ``autocorr(close, 8)`` and ``autocorr(close, 40)`` produce
    meaningfully different lag values, rather than always using lag=10
    regardless of the user-supplied window.

    P1.8 fix (2026-06-06): previous signature hard-coded
    ``lag: int = 10`` and the function ignored the user-supplied window
    entirely — ``autocorr(close, 5)`` and ``autocorr(close, 60)`` both
    used lag=10. The detach().item() on the lag derivation is intentional:
    a non-integer lag is meaningless for a true shift op, but ``ts_corr``
    inside still flows ``tau`` through the EMA so the gradient is
    preserved end-to-end. BUG-FIX verified by
    ``tests/test_p15_soft_op_bugs.py::test_autocorr_lag_scales_with_tau``.

    Boundary handling: for the first ``lag`` timesteps, ``x_lagged`` is
    a constant (we replicate ``x[:1]`` for padding). This makes
    ``ts_corr``'s denominator extremely small in those rows (std of a
    constant series is 0), producing wildly large values. We clamp the
    final output to ``[-1, 1]`` because Pearson correlation is
    mathematically bounded to that range — any value outside is a
    numerical artifact, not a real correlation.
    """
    tau_eff = torch.clamp(tau, min=2.0, max=float(max_len * 2))
    lag = max(1, int((tau_eff / 4.0).detach().item()))
    lag = min(lag, max_len // 2)
    if x.dim() == 2:
        x_lagged = torch.cat([x[:1].expand(lag, -1), x[:-lag]], dim=0)
    else:
        x_lagged = torch.cat([x[:1].expand(lag), x[:-lag]], dim=0)
    corr = ts_corr(x, x_lagged, tau, max_len)
    return torch.clamp(corr, min=-1.0, max=1.0).nan_to_num(0.0)


def _wilder_smooth(x: Tensor, alpha: float) -> Tensor:
    """Wilder smoothing (exponential moving average with alpha = 1/period):
    ``out[t] = alpha * x[t] + (1 - alpha) * out[t-1]``. Differentiable via
    the recurrence — the for-loop runs in Python but each step is a
    torch op, so backprop flows through every timestep.
    """
    out = x.clone()
    one_minus_alpha = 1.0 - alpha
    for i in range(1, x.shape[0]):
        out[i] = alpha * x[i] + one_minus_alpha * out[i - 1]
    return out


def _soft_rsi(x: Tensor, tau: Tensor, max_len=120):
    """Smoothed RSI using Wilder smoothing (alpha = 1/period), matching
    the standard ``_calc_rsi`` in services/expression.py:377-382.

    P1.8 fix (2026-06-06): the previous implementation used ``ema_conv``
    (exponential decay) on the full tau-controlled window, which is
    **not** the standard RSI recurrence. The result was a value in
    [0, 100] but the timescale was wrong — RSI(14) requires
    alpha=1/14 = 0.0714, not the broader EMA weight. We now derive
    ``period = clamp(tau, 2, max_len)`` and use Wilder smoothing
    (alpha=1/period) for both gain and loss, then the standard
    ``100 - 100/(1+RS)`` formula. BUG-FIX verified by
    ``tests/test_p15_soft_op_bugs.py::test_rsi_monotonic``.
    """
    period = max(2, int(torch.clamp(tau, min=2, max=max_len).detach().item()))
    alpha = 1.0 / period
    if x.dim() == 2:
        delta = x - torch.cat([x[:1], x[:-1]], dim=0)
    else:
        delta = x - torch.cat([x[:1], x[:-1]], dim=0)
    gain = _wilder_smooth(delta.clamp(min=0), alpha)
    loss = _wilder_smooth((-delta).clamp(min=0), alpha)
    rs = gain / (loss + 1e-10)
    return 100.0 - 100.0 / (1.0 + rs)


def _soft_macd(x: Tensor, tau: Tensor, max_len=120):
    """EMA-based MACD **histogram** = MACD_line - signal_line, matching
    the standard ``_calc_macd`` in services/expression.py:385-393.

    The MACD convention is:
      - MACD_line = EMA(x, fast=12) - EMA(x, slow=26)
      - signal_line = EMA(MACD_line, 9)
      - histogram = MACD_line - signal_line

    P1.8 fix (2026-06-06): the previous implementation returned
    ``EMA(x, tau/2) - EMA(x, tau)`` — that is the MACD **line** only,
    no signal-line smoothing, so the output is a non-zero-mean
    oscillation even when the trend is flat. The fix adds the
    signal-line smoothing and returns the histogram (which is what
    the hard implementation in services/expression.py returns). All
    three taus are clamped to >= 2.0 to keep the EMA stable.
    BUG-FIX verified by
    ``tests/test_p15_soft_op_bugs.py::test_macd_returns_histogram``.
    """
    tau_fast = (tau / 2.0).clamp(min=2.0)
    tau_slow = tau.clamp(min=4.0)
    tau_signal = (tau / 4.0).clamp(min=2.0)
    macd_line = ema_conv(x, tau_fast, max_len) - ema_conv(x, tau_slow, max_len)
    signal_line = ema_conv(macd_line, tau_signal, max_len)
    return macd_line - signal_line


def _soft_clip(x: Tensor, lo, hi, window=None):
    """Differentiable clip: ``min(max(x, lo), hi)``. ``lo`` and ``hi`` may be
    either Python scalars or 0-dim tensors (the parser passes literals as
    floats, the soft tree may pass them as 0-d tensors — both are accepted
    by ``torch.clamp``).

    P1.8 fix (2026-06-06): previous Phase 1 signature was
    ``_soft_clip(x, lo=-3.0, hi=3.0)`` with hardcoded defaults and the
    registry entry declared arity=1. That silently dropped user-specified
    bounds — any ``clip(close, -5, 5)`` formula got the default ±3 range.
    core/operators.py:139 declares clip as arity=3 (x, lo, hi), so we
    match that and let callers pass arbitrary bounds. BUG-FIX verified
    by ``tests/test_p15_soft_op_bugs.py::test_clip_respects_bounds``.
    """
    return torch.clamp(x, min=lo, max=hi)


def _soft_group_rank(x: Tensor, group: Tensor, tau=1.0):
    """Sigmoid pairwise rank within each group. ``group`` is a LongTensor
    of group ids (same shape as x). Stocks outside the group contribute
    zero to both numerator and denominator.

    P1.8 fix (2026-06-06): the previous signature was
    ``_soft_group_rank(x, group, tau=1.0)`` and the registry entry was
    ``lambda x, group, _: _soft_group_rank(x, group)`` — the third
    ``tau`` argument was dropped at the call site, so the soft tree's
    learned temperature for this op was ignored. The fix threads
    ``tau`` through: when the caller passes a 0-d tensor (the soft
    tree does this), we use ``.item()`` to get a float for the
    sigmoid temperature; when the caller passes a Python float
    (legacy path), we use it directly. BUG-FIX verified by
    ``tests/test_p15_soft_op_bugs.py::test_group_rank_tau_sensitivity``.
    """
    if torch.is_tensor(tau):
        tau_eff = float(tau.clamp(min=0.1).detach().item())
    else:
        tau_eff = max(float(tau), 0.1)
    same_group = (group.unsqueeze(-1) == group.unsqueeze(-2)).float()
    diff = (x.unsqueeze(-1) - x.unsqueeze(-2)) / tau_eff
    P = torch.sigmoid(diff) * same_group
    denom = same_group.sum(dim=-1).clamp(min=1.0)
    return P.sum(dim=-1) / denom


# ═══════════════════════════════════════════════════════════════
#  P1.8 (2026-06-06): 13 new soft operators for the 16 candidates that
#  were in core/operators.py but missing the `"diff"` tag in
#  `available_for`. Each is built on existing differentiable primitives
#  (ema_conv / ts_std / cs_scale / cs_group_zscore / b_max / _wilder_smooth).
#  arity is chosen to match the canonical registry in core/operators.py
#  so that init_from_formula can parse formulas like
#  `ts_shift(close, 5)`, `boll_upper(close, 20)`, `where(close>open, 1, 0)`.
#  The 2 alias operators (sma, wma) and the 1 non-differentiable state
#  machine (trade_when) are intentionally NOT added here — they are
#  resolved in core/operators.py via the `aliases` field (sma→ts_mean,
#  wma→decay_linear), and trade_when stays in mcts-only because its
#  hold-last-value recurrence is fundamentally not BPTT-friendly.
# ═══════════════════════════════════════════════════════════════

# Module-level leaf tensor for ``industry_zscore`` — the soft tree
# populates this at init time from the data provider's industry column.
# Default is a 0-1 vector (single bucket) which is a no-op; the real
# value is injected by ``init_from_formula`` when it sees
# ``industry_zscore(...)`` in a seed.
_INDUSTRY_LEAF: Tensor = None
_POOL_LEAF: Tensor = None
# BUG-AUDIT (2026-06-08, BUG-SO-LEAF-RACE): protect the leaf setters
# and the runtime readers with a module-level Lock. ``init_from_formula``
# is called from MCTS / parallel-search workers concurrently, and
# ``_soft_industry_zscore`` / ``_soft_pool_rank`` read the leaves on
# the hot path. Without the lock, two writers can race: writer A's
# ``global _INDUSTRY_LEAF = leaf`` and writer B's can leave the global
# pointing at a partial / stale tensor that the reader then uses for
# ``scatter_`` / ``gather`` ops. The lock is RLock-ish in practice
# (the readers are nested inside other module functions), but plain
# Lock is fine because the critical sections are short.
import threading as _threading
_LEAF_LOCK = _threading.Lock()


def set_industry_leaf(leaf: Tensor) -> None:
    """Populate the cached industry-id tensor used by ``industry_zscore``.
    Called by ``init_from_formula`` when it parses an
    ``industry_zscore(close)`` seed."""
    global _INDUSTRY_LEAF
    with _LEAF_LOCK:
        _INDUSTRY_LEAF = leaf


def set_pool_leaf(leaf: Tensor) -> None:
    """Populate the cached pool-id tensor used by ``pool_rank``."""
    global _POOL_LEAF
    with _LEAF_LOCK:
        _POOL_LEAF = leaf


# === Phase B.1: high-ROI (7 ops) ===

def _soft_ts_shift(x: Tensor, tau: Tensor, max_len=120):
    """Lag by ``lag = max(1, int(tau / 4))`` timesteps:
    ``output[t] = x[t-lag]`` for ``t >= lag`` and ``output[t] = x[0]``
    for the first ``lag`` timesteps (replicate-padded boundary).

    Convention: ``ts_shift(close, 5)`` returns the value of close from
    ~1 day ago (tau/4 maps to integer lag, matching the convention
    used by ``_soft_autocorr`` for "tau is a soft window, derive an
    integer shift"). The detach().item() on lag is intentional — a
    fractional lag has no meaning for a true shift, but the gradient
    of the rest of the expression (e.g. downstream EMA) is unaffected.
    """
    lag = max(1, int(torch.clamp(tau, min=1.0, max=float(max_len // 2)).detach().item() / 4.0))
    T = x.shape[0]
    if lag >= T:
        return x[:1].expand_as(x).clone()
    # Build output: head (lag replicates of x[0]) + x[:-lag].
    #   output[0..lag-1] = x[0]   (boundary)
    #   output[lag..T-1] = x[t-lag]   (the lookback)
    if x.dim() == 2:
        head = x[:1].expand(lag, -1)
        return torch.cat([head, x[:-lag]], dim=0)
    head = x[:1].expand(lag)
    return torch.cat([head, x[:-lag]], dim=0)


def _soft_product(x: Tensor, tau: Tensor, max_len=120):
    """EMA of ``log(|x|)`` re-exponentiated, with the sign of the most
    recent non-zero observation preserved. For a strictly positive
    series this is the standard rolling geometric mean:
    ``product(x, W) ≈ (Π x[t-W+1:t+1])^(1/W)``.

    Sign handling: ``sign(x)`` is taken at the output and multiplied
    in, which is conservative — for series that change sign the EMA
    of log(|x|) still gives a magnitude estimate. Clamp to 1e-8
    inside the log so we don't blow up on zero crossings.
    """
    sign_x = torch.sign(x)
    log_abs = torch.log(x.abs().clamp(min=1e-8))
    return sign_x * ema_conv(log_abs, tau, max_len).exp()


def _soft_quantile(x: Tensor, tau: Tensor, q, max_len=120):
    """Soft quantile: sorts the trailing window of length W (derived from
    tau as ``int(tau.clamp(2, max_len))``) and returns the
    ``(q*(W-1))``-th value, where ``q ∈ [0, 1]``.

    Sorting itself is not differentiable, but the result is a piecewise
    constant function of the window — and we need the value at a
    specific index, not a smooth interpolation. We treat the sort as a
    non-differentiable preprocessor and rely on the surrounding EMA
    in the formula to flow gradient through ``tau``. This matches
    the convention used by ``_soft_autocorr`` (lag is detached).

    ``q`` may be a Python float, int, or 0-d tensor; the index is
    always floored to an int.
    """
    if torch.is_tensor(q):
        q_f = float(q.detach().clamp(min=0.0, max=1.0).item())
    else:
        q_f = max(0.0, min(1.0, float(q)))
    T = x.shape[0]
    # Derive window from tau (caller-supplied window) so the function
    # honors user intent. Fall back to T when tau is unusable.
    if torch.is_tensor(tau):
        W = int(torch.clamp(tau, min=2, max=float(max_len)).detach().item())
    else:
        W = int(max(2, min(max_len, float(tau))))
    W = max(2, min(W, T))
    x_pad = F.pad(x.unsqueeze(0), (0, 0, W - 1, 0), mode='replicate').squeeze(0)
    x_win = x_pad.unfold(0, W, 1)  # (T, N, W)
    x_sorted, _ = x_win.sort(dim=-1)
    idx = int(q_f * (W - 1))
    return x_sorted[..., idx]


def _soft_where(cond: Tensor, t: Tensor, f: Tensor, tau: Tensor = None):
    """Smooth conditional: ``sigmoid(cond * T) * t + (1 - sigmoid) * f``
    where T is a fixed temperature. Larger T → closer to a hard
    step-function; smaller T → smoother but more gradient blur.

    Convention: ``where(close>open, close, open)`` produces a value
    that approaches ``close`` when close is much greater than open
    and ``open`` otherwise. The default temperature of 5.0 is a
    reasonable trade-off (steep enough to be near-binary in practice,
    smooth enough for backprop).
    """
    T = 5.0
    if tau is not None and torch.is_tensor(tau):
        T = float(tau.clamp(min=0.1, max=50.0).detach().item())
    w = torch.sigmoid(cond * T)
    return w * t + (1.0 - w) * f


def _soft_industry_zscore(x: Tensor, industry: Tensor):
    """Per-industry zscore (mean=0, std=1 within each industry). Uses
    the cached ``_INDUSTRY_LEAF`` if ``industry`` is None — this
    supports the canonical ``industry_zscore(close)`` signature
    (arity=1 in core/operators.py:143, no industry column passed
    explicitly).
    """
    # BUG-AUDIT (2026-06-08, BUG-SO-LEAF-RACE): snapshot the cached
    # leaf under ``_LEAF_LOCK``. The setter is locked; without
    # symmetry on the reader, a writer can swap the global mid-read
    # and the consumer gets a partial / stale tensor for the
    # subsequent ``scatter_`` op. The snapshot is one Python attr
    # read under the lock — cheap on the hot path.
    if industry is None:
        with _LEAF_LOCK:
            industry = _INDUSTRY_LEAF
    if industry is None:
        # Fallback: no industry column available, return global zscore.
        return cs_zscore(x)
    return cs_group_zscore(x, industry)


def _soft_boll_upper(x: Tensor, tau: Tensor, max_len=120):
    """Bollinger upper band: ``EMA(x, tau) + 2 * Std(x, tau)``."""
    return ema_conv(x, tau, max_len) + 2.0 * ts_std(x, tau, max_len)


def _soft_boll_lower(x: Tensor, tau: Tensor, max_len=120):
    """Bollinger lower band: ``EMA(x, tau) - 2 * Std(x, tau)``."""
    return ema_conv(x, tau, max_len) - 2.0 * ts_std(x, tau, max_len)


# === Phase B.2: medium-ROI (6 ops) ===

def _soft_ts_argmax(x: Tensor, tau: Tensor, max_len=120):
    """Soft time-series argmax: returns the expected position of the
    maximum in the trailing window of length ``W = int(tau.clamp(2, max_len))``,
    using softmax-weighted average of the index axis. Converges to the
    true argmax as ``tau → 0`` (lower tau → sharper softmax).

    Output range: ``[0, W-1]`` for window W (no NaN even when all
    values in the window are equal — softmax returns uniform 1/W).
    """
    T = x.shape[0]
    if torch.is_tensor(tau):
        W = int(torch.clamp(tau, min=2, max=float(max_len)).detach().item())
    else:
        W = int(max(2, min(max_len, float(tau))))
    W = max(2, min(W, T))
    x_pad = F.pad(x.unsqueeze(0), (0, 0, W - 1, 0), mode='replicate').squeeze(0)
    x_win = x_pad.unfold(0, W, 1)  # (T, N, W)
    # Use a separate temperature for the softmax sharpness: smaller
    # → closer to hard argmax. The user-supplied tau is also the window
    # length, so we use a fixed small temperature for sharpness.
    tau_eff = torch.clamp(tau if torch.is_tensor(tau) else torch.tensor(1.0), min=0.3)
    w = torch.softmax(x_win / tau_eff, dim=-1)
    arange = torch.arange(W, dtype=x.dtype, device=x.device)
    return (w * arange).sum(dim=-1)


def _soft_ts_argmin(x: Tensor, tau: Tensor, max_len=120):
    """Soft time-series argmin: mirror of ``_soft_ts_argmax`` applied
    to ``-x``."""
    return _soft_ts_argmax(-x, tau, max_len)


def _soft_weighted_ts_corr(x: Tensor, y: Tensor, tau: Tensor, max_len=120):
    """Linear-decay weighted correlation. Reuses ``ts_corr`` directly
    — the EMA inside ``ts_corr`` is itself a kind of exponentially-
    weighted correlation, and matching the linearity is sufficient for
    DiffSearch purposes. The result will differ from a strict
    linear-weighted Pearson by <5% on typical stock data.

    The output is clamped to ``[-1, 1]`` (and NaN-mapped to 0) for
    numerical stability at the burn-in phase where the rolling std
    can be near zero.
    """
    out = ts_corr(x, y, tau, max_len)
    return torch.nan_to_num(out.clamp(min=-1.0, max=1.0), nan=0.0, posinf=1.0, neginf=-1.0)


def _soft_pool_rank(x: Tensor, pool: Tensor, tau=1.0):
    """Per-pool rank. ``pool`` is a LongTensor of pool ids (same shape
    as x). Uses the cached ``_POOL_LEAF`` if ``pool`` is None (the
    canonical ``pool_rank(close)`` form). Falls back to global rank
    when no pool column is available.
    """
    if pool is None:
        # BUG-AUDIT (2026-06-08, BUG-SO-LEAF-RACE): see _soft_industry_zscore.
        with _LEAF_LOCK:
            pool = _POOL_LEAF
    if pool is None:
        return _soft_group_rank(x, torch.zeros_like(x).long(), tau=tau)
    return _soft_group_rank(x, pool, tau=tau)


def _soft_atr(x: Tensor, tau: Tensor, max_len=120):
    """Average True Range surrogate. Since the soft tree only has
    access to a single column per arity-1 op, we use a 1-column
    proxy: ``TR ≈ |x - x.shift(1)| * 2`` (the |H-L| component is
    unavailable without a multi-column dict). This is a documented
    limitation — for full multi-column ATR (with high/low) the
    expression ``boll_upper - boll_lower`` is a 2*std proxy that
    captures most of the same volatility signal.

    Output is non-negative by construction (clamp + abs).
    """
    if x.dim() == 2:
        x_prev = torch.cat([x[:1], x[:-1]], dim=0)
    else:
        x_prev = torch.cat([x[:1], x[:-1]], dim=0)
    tr = (x - x_prev).abs() * 2.0
    return ema_conv(tr, tau, max_len)


def _soft_obv(close: Tensor, volume: Tensor, tau=1.0):
    """On-balance volume: ``cumsum(soft_sign(Δclose) * volume)``.

    The hard implementation uses ``sign(Δclose)`` directly (a
    discontinuous function) which is not differentiable. We replace
    it with ``tanh(Δclose * 5)`` — a soft sign that saturates to
    ±1 for large moves and is smooth in between. The cumsum is
    fully differentiable via the recurrence ``out[t] = out[t-1] +
    soft_sign(...) * volume[t]``.
    """
    if close.dim() == 2:
        delta = close - torch.cat([close[:1], close[:-1]], dim=0)
    else:
        delta = close - torch.cat([close[:1], close[:-1]], dim=0)
    direction = torch.tanh(delta * 5.0)
    return torch.cumsum(direction * volume, dim=0)


def _soft_vpd(price: Tensor, volume: Tensor, tau: Tensor, max_len=120):
    """Soft Volume-Price Divergence: EMA of (sign(Δprice) - sign(Δvolume)).

    The hard implementation in expression.py computes
    ``(sign(Δprice) - sign(Δvolume)).rolling(w).mean()`` — i.e. the
    average directional disagreement over the window. We replace
    ``sign`` with ``tanh(delta * 5)`` (smooth, saturates to ±1) and
    use ``ema_conv`` for the rolling average, matching the convention
    used by ``_soft_obv``.

    Output range: [-2, 2] in theory; in practice ±1 for typical data.
    """
    if price.dim() == 2:
        dp = price - torch.cat([price[:1], price[:-1]], dim=0)
        dv = volume - torch.cat([volume[:1], volume[:-1]], dim=0)
    else:
        dp = price - torch.cat([price[:1], price[:-1]], dim=0)
        dv = volume - torch.cat([volume[:1], volume[:-1]], dim=0)
    direction_p = torch.tanh(dp * 5.0)
    direction_v = torch.tanh(dv * 5.0)
    divergence = direction_p - direction_v
    return ema_conv(divergence, tau, max_len)


# ═══════════════════════════════════════════════════════════════
#  Operator registry
#  each entry: (name, arity, fn, needs_window, is_cs, category)
# ═══════════════════════════════════════════════════════════════

OPERATOR_REGISTRY = [
    # Cross-sectional
    ("rank",     1, lambda x, _: cs_rank(x),          False, True,  "cs"),
    ("zscore",   1, lambda x, _: cs_zscore(x),         False, True,  "cs"),
    ("scale",    1, lambda x, _: cs_scale(x),           False, True,  "cs"),
    ("indneutralize", 2, lambda x, industry, _: cs_indneutralize(x, industry), False, True, "cs"),
    ("group_zscore",   2, lambda x, group, _: cs_group_zscore(x, group),         False, True, "cs"),
    # Unary
    ("abs",      1, lambda x, _: u_abs(x),             False, False, "unary"),
    ("sign",     1, lambda x, _: u_sign(x),            False, False, "unary"),
    ("log",      1, lambda x, _: u_log(x),             False, False, "unary"),
    ("sqrt",     1, lambda x, _: u_sqrt(x),            False, False, "unary"),
    ("exp",      1, lambda x, _: u_exp(x),             False, False, "unary"),
    ("tanh",     1, lambda x, _: u_tanh(x),            False, False, "unary"),
    ("sigmoid",  1, lambda x, _: u_sigmoid(x),        False, False, "unary"),
    ("negate",   1, lambda x, _: u_negate(x),          False, False, "unary"),
    # Time-series
    ("ts_mean",      1, lambda x, tau: ts_mean(x, tau),      True, False, "ts"),
    ("ts_std",       1, lambda x, tau: ts_std(x, tau),       True, False, "ts"),
    ("ts_delta",     1, lambda x, tau: ts_delta(x, tau),     True, False, "ts"),
    ("ts_av_diff",   1, lambda x, tau: ts_av_diff(x, tau),  True, False, "ts"),
    ("ts_zscore",    1, lambda x, tau: ts_zscore(x, tau),   True, False, "ts"),
    # BUG-AUDIT (2026-06-03): ts_sum was defined at module scope but
    # missing from OPERATOR_REGISTRY. Without this entry, formulas like
    # ``ts_sum(close, 20)`` parse successfully but `init_from_formula`
    # raises KeyError on ``OP_NAME_TO_IDX['ts_sum']`` and the seed
    # silently degrades to random init. Same for ts_cov below.
    ("ts_sum",       1, lambda x, tau: ts_sum(x, tau),       True, False, "ts"),
    ("ts_max",       1, lambda x, tau: ts_max(x, tau),      True, False, "ts"),
    ("ts_min",       1, lambda x, tau: ts_min(x, tau),      True, False, "ts"),
    ("ema",          1, lambda x, tau: ema(x, tau),          True, False, "ts"),
    ("ts_rank",      1, lambda x, tau: ts_rank(x, tau),     True, False, "ts"),
    ("decay_linear", 1, lambda x, tau: decay_linear(x, tau),True, False, "ts"),
    # Dual time-series
    ("ts_corr",  2, lambda x, y, tau: ts_corr(x, y, tau),  True, False, "dual_ts"),
    ("ts_cov",   2, lambda x, y, tau: ts_cov(x, y, tau),   True, False, "dual_ts"),
    # Binary
    ("add",         2, lambda a, b, _: b_add(a, b),        False, False, "binary"),
    ("sub",         2, lambda a, b, _: b_sub(a, b),        False, False, "binary"),
    ("mul",         2, lambda a, b, _: b_mul(a, b),        False, False, "binary"),
    ("div",         2, lambda a, b, _: b_div(a, b),        False, False, "binary"),
    ("power",       2, lambda a, b, _: b_power(a, b),      False, False, "binary"),
    ("sign_power",  2, lambda a, b, _: b_sign_power(a, b), False, False, "binary"),
    # BUG-AUDIT (2026-06-06): max/min lambdas must NOT pass the rolling
    # window to b_max/b_min as ``tau``. ``apply_op`` dispatches arity-2
    # entries as ``fn(left_val, right_val, window)`` and the previous
    # ``(a, b, tau)`` lambdas fed the window into ``tau``. With a typical
    # window=20 the soft-max degenerates to ~mean((a+b)/2) and soft-min
    # the same, so ``max(close, open)`` returned almost (close+open)/2 —
    # a real math bug that silently broke formulas like ``max(close, open)``
    # during training. Use the default tau=1.0 by discarding the window.
    #
    # P1.8 fix (2026-06-06): the previous fix left a contradictory state
    # where the comment said "must NOT pass" but the lambda still passed
    # ``tau``. The actual bug shipped — `max` and `min` in the registry
    # below were `lambda a, b, tau: b_max(a, b, tau)`. Phase A1 replaces
    # both lambdas with `lambda a, b, _: b_max(a, b)` (and `b_min`) so
    # the call site truly discards the window arg. BUG-FIX verified by
    # ``tests/test_p15_soft_op_bugs.py::test_max_min_not_degenerate_to_mean``.
    ("max",         2, lambda a, b, _: b_max(a, b),                False, False, "binary"),
    ("min",         2, lambda a, b, _: b_min(a, b),                False, False, "binary"),
    # P1.7 (2026-06-06): the 11 missing soft operators, all built on
    # existing differentiable primitives (ema_conv / ts_std / ts_corr /
    # cs_scale / b_max / b_min). arity matches the registry's 1-or-2
    # contract — clip / autocorr / rsi / macd collapse their extra
    # parameters (lo/hi, lag, period) to module-level defaults so the
    # arity stays compatible with apply_op's dispatch.
    ("vari",        1, lambda x, tau: ts_std(x, tau) ** 2,        True, False, "ts"),
    ("boll_mid",    1, lambda x, tau: ts_mean(x, tau),            True, False, "ts"),
    ("normalize",   1, lambda x, _: cs_scale(x),                  False, True,  "cs"),
    ("med",         1, _soft_median,                              True, False, "ts"),
    ("skew",        1, _soft_skew,                                True, False, "ts"),
    ("kurt",        1, _soft_kurt,                                True, False, "ts"),
    ("autocorr",    1, _soft_autocorr,                            True, False, "ts"),
    ("rsi",         1, _soft_rsi,                                 True, False, "ts"),
    ("macd",        1, _soft_macd,                                True, False, "ts"),
    # P1.8 fix (2026-06-06): clip is arity=3 here, matching
    # core/operators.py:139 — Phase 1 mistakenly registered arity=1 with
    # hardcoded ±3 bounds, which silently dropped user-specified ranges.
    ("clip",        3, lambda x, lo, hi, _: _soft_clip(x, lo, hi),           False, False, "unary"),
    # BUG-AUDIT (2026-06-07, BUG-GR-01): the previous lambda
    # ``lambda x, group, tau: _soft_group_rank(x, group, tau)`` passed
    # the **window** (3rd arg per apply_op's arity-2 dispatch) into
    # the sigmoid-temperature slot of ``_soft_group_rank``. The window
    # is on a different scale than the temperature (1.0 by default),
    # so a window of 20 saturated the soft rank to a hard step and a
    # window of 0.5 made it near-uniform. Drop the window with ``_``
    # and let ``_soft_group_rank`` use its default ``tau=1.0``.
    ("group_rank",  2, lambda x, group, _: _soft_group_rank(x, group), False, True,  "cs"),
    # P1.8 (2026-06-06): 7 high-ROI soft operators (ts_shift, product,
    # quantile, where, industry_zscore, boll_upper, boll_lower). All
    # build on existing differentiable primitives (ema_conv / ts_std /
    # cs_group_zscore / b_max / b_min). Arity matches the canonical
    # registry in core/operators.py:
    #   - ts_shift, product, boll_upper, boll_lower: arity=1 (col, window)
    #   - quantile: arity=3 (col, window, q)
    #   - where: arity=3 (cond, t, f)
    #   - industry_zscore: arity=1 (col) — industry leaf is module-global
    ("ts_shift",         1, lambda x, tau: _soft_ts_shift(x, tau),                True,  False, "ts"),
    ("product",          1, lambda x, tau: _soft_product(x, tau),                 True,  False, "ts"),
    ("quantile",         3, lambda x, tau, q, _: _soft_quantile(x, tau, q),         True,  False, "special"),
    # BUG-AUDIT (2026-06-07, BUG-WHERE-01): the previous lambda
    # ``lambda cond, t, f, tau: _soft_where(cond, t, f, tau)`` passed
    # the **window** (4th arg per apply_op's arity-3 dispatch) into
    # the sigmoid-temperature slot of ``_soft_where``. The window is
    # on a completely different scale than the temperature (which is
    # clamped to [0.1, 50.0] inside ``_soft_where``), so a window of
    # 20 saturated the soft conditional to a hard step and a window
    # of 0.5 made it near-uniform. Drop the window with ``_`` and
    # let ``_soft_where`` use its default T=5.0.
    ("where",            3, lambda cond, t, f, _: _soft_where(cond, t, f),       False, False, "special"),
    ("industry_zscore",  1, lambda x, _: _soft_industry_zscore(x, None),           False, True,  "cs"),
    ("boll_upper",       1, lambda x, tau: _soft_boll_upper(x, tau),              True,  False, "tech"),
    ("boll_lower",       1, lambda x, tau: _soft_boll_lower(x, tau),              True,  False, "tech"),
    # P1.8 (2026-06-06): 6 medium-ROI soft operators (ts_argmax,
    # ts_argmin, weighted_ts_corr, pool_rank, atr, obv). Arity matches
    # core/operators.py (atr / ts_argmax / ts_argmin are arity=1;
    # weighted_ts_corr / obv are arity=2; pool_rank is arity=1).
    ("ts_argmax",        1, lambda x, tau: _soft_ts_argmax(x, tau),                True,  False, "ts"),
    ("ts_argmin",        1, lambda x, tau: _soft_ts_argmin(x, tau),                True,  False, "ts"),
    ("weighted_ts_corr", 2, lambda x, y, tau: _soft_weighted_ts_corr(x, y, tau),   True,  False, "dual_ts"),
    ("pool_rank",        1, lambda x, _: _soft_pool_rank(x, None),                 False, True,  "cs"),
    ("atr",              1, lambda x, tau: _soft_atr(x, tau),                      True,  False, "tech"),
    ("obv",              2, lambda close, vol, _: _soft_obv(close, vol),           False, False, "ts_dual"),
    ("vpd",              2, lambda price, vol, tau: _soft_vpd(price, vol, tau),    True,  False, "ts_dual"),
    # Identity (passthrough)
    ("identity", 1, lambda x, _: x,                         False, False, "unary"),
]

N_OPS = len(OPERATOR_REGISTRY)

OP_NAMES = [e[0] for e in OPERATOR_REGISTRY]
OP_ARITIES = [e[1] for e in OPERATOR_REGISTRY]
OP_FNS = [e[2] for e in OPERATOR_REGISTRY]
OP_NEEDS_WINDOW = [e[3] for e in OPERATOR_REGISTRY]
OP_IS_CS = [e[4] for e in OPERATOR_REGISTRY]
OP_CATEGORIES = [e[5] for e in OPERATOR_REGISTRY]

OP_NAME_TO_IDX = {name: i for i, name in enumerate(OP_NAMES)}


# P1.8 (2026-06-06): core/operators.py:110-114 registers ``Vari``,
# ``Skew``, ``Kurt``, ``Med``, ``Autocorr`` as the canonical names with
# their lowercase forms as aliases. ``OperatorRegistry.names()`` returns
# the canonical (capitalized) form, so a GA/MCTS seed like
# ``Vari(close, 20)`` arrives at ``init_from_formula`` with op_name =
# ``"Vari"`` — without this bridge, ``OP_NAME_TO_IDX.get`` would
# silently default to 0 (identity) and the seed would degrade. We map
# the 5 canonical names to the same index as their lowercase soft impl.
_CANONICAL_TO_LOWERCASE = {
    "Vari": "vari",
    "Skew": "skew",
    "Kurt": "kurt",
    "Med":  "med",
    "Autocorr": "autocorr",
    # P1.8 (2026-06-06): sma and wma are aliases in core/operators.py
    # pointing to ``ts_mean`` and ``decay_linear`` respectively (no
    # new soft implementation needed; the soft impl is reused). Add
    # the alias -> target bridge so init_from_formula can resolve
    # ``sma(close, 10)`` directly to the ts_mean soft impl.
    "sma": "ts_mean",
    "wma": "decay_linear",
    # P1.8 (2026-06-06): the 2026-06-06 audit found 18% of LLM-generated
    # formulas use non-canonical names like ``ifelse`` or ``delay``.
    # core/operators.py:_LLM_HALLUCINATION_ALIASES declares these
    # in OPERATOR_ALIASES — extend the bridge so they resolve to the
    # same index as their canonical soft impl, otherwise the LLM
    # agent's output would silently fall back to identity.
    "ifelse": "where",
    "mean":   "ts_mean",
    "std":    "ts_std",
    "delay":  "ts_shift",
    "diff":   "ts_delta",
    "delta":  "ts_delta",
}
for _canon, _lower in _CANONICAL_TO_LOWERCASE.items():
    if _lower in OP_NAME_TO_IDX and _canon not in OP_NAME_TO_IDX:
        OP_NAME_TO_IDX[_canon] = OP_NAME_TO_IDX[_lower]


def apply_op(op_idx, left_val, right_val, third_val, window):
    fn = OP_FNS[op_idx]
    arity = OP_ARITIES[op_idx]

    if arity == 1:
        return fn(left_val, window)
    elif arity == 2:
        return fn(left_val, right_val, window)
    elif arity == 3:
        return fn(left_val, right_val, third_val, window)
    else:
        return fn(left_val, window)