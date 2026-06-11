"""Differentiable alpha expression tree.

Migrated from diff_alpha_poc/soft_tree.py.
Supports seed initialization from existing formula strings via init_from_formula.
"""
# BUG-AUDIT fix (Bug 10): defer torch loading via importlib so this module
# can be imported on a torch-free host. See soft_ops.py for full rationale.
import importlib as _il

_torch_spec = _il.util.find_spec("torch")
if _torch_spec is not None:
    torch = _il.import_module("torch")
    nn = _il.import_module("torch.nn")
    F = _il.import_module("torch.nn.functional")
else:
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

from .config import N_VARS, MIN_WINDOW, MAX_WINDOW
from qsearch.engine.diff.soft_ops import logit_to_window, apply_op, N_OPS, cs_zscore


def nan_to_num_safe(x, replace=0.0):
    return torch.nan_to_num(x, nan=replace, posinf=1e6, neginf=-1e6)


def _normalize(x):
    return cs_zscore(x)


def finite_difference_grad(tree, var_tensors, forward_fn, eps=1e-3):
    """Approximate ∂loss/∂(leaf parameters) via central differences.

    Fallback path when autograd produces NaN/inf gradients — for example
    when ``cs_rank``'s sigmoid sum overflows or when ``ema_conv``'s
    exponential weights blow up under extreme inputs. The central
    difference scheme is O(2·P) forwards where P = number of leaf params,
    so we only call this from the NaN-recovery branch in trainer.py.

    Args:
        tree: a ``DiffAlphaTree`` whose leaf parameters need gradients.
        var_tensors: list[Tensor] (length N_VARS) — variable inputs.
        forward_fn: callable(tree, var_tensors) -> scalar loss Tensor
            (typically the rank-IC loss; must be differentiable w.r.t.
            the leaf parameters' ``.data`` field).
        eps: finite-difference step size. Default 1e-3 (rough first
            order; loss surfaces in DiffSearch are smooth at 1e-3).

    Returns:
        dict[id(param)] -> Tensor of the same shape as ``param.data``
        containing the FD gradient estimate.
    """
    if torch is None:
        raise RuntimeError("finite_difference_grad requires PyTorch")
    grads = {}
    for param in tree.parameters():
        if not param.requires_grad:
            continue
        flat = param.data.view(-1)
        grad_flat = torch.zeros_like(flat)
        for i in range(flat.numel()):
            orig = flat[i].item()
            # f(x + eps)
            flat[i] = orig + eps
            loss_plus = forward_fn(tree, var_tensors)
            # f(x - eps)
            flat[i] = orig - eps
            loss_minus = forward_fn(tree, var_tensors)
            # Restore before computing grad to avoid drift in subsequent steps.
            flat[i] = orig
            if torch.isfinite(loss_plus) and torch.isfinite(loss_minus):
                grad_flat[i] = (loss_plus - loss_minus) / (2 * eps)
            else:
                # One-sided fallback if the +eps step went out of finite range.
                if torch.isfinite(loss_minus):
                    grad_flat[i] = (loss_minus - float('inf')) / (-eps)
                else:
                    grad_flat[i] = 0.0
        grads[id(param)] = grad_flat.view_as(param.data)
    return grads


def apply_fd_grads(tree, fd_grads):
    """Inject finite-difference gradients into ``param.grad`` in-place.

    Used by trainer.py after ``loss.backward()`` raises or produces a
    non-finite tensor. Subsequent ``optimizer.step()`` will then use the
    FD estimate instead of zeros.
    """
    for param in tree.parameters():
        if id(param) in fd_grads:
            if param.grad is None:
                param.grad = torch.zeros_like(param.data)
            param.grad.data.copy_(fd_grads[id(param)])


if nn is not None:
    class DiffAlphaNode(nn.Module):
        def __init__(self, n_ops=N_OPS):
            super().__init__()
            self.op_logits = nn.Parameter(torch.randn(n_ops) * 0.02)
            self.window_logit = nn.Parameter(torch.tensor(0.0))
            self.gate_logit = nn.Parameter(torch.tensor(-2.0))

        def forward(self, left_val, right_val, third_val,
                    tau_op, tau_window, tau_gate):
            win = logit_to_window(self.window_logit, MIN_WINDOW, MAX_WINDOW)

            n_ops = len(self.op_logits)
            out_shape = left_val.shape
            all_outs = torch.zeros(out_shape[0], out_shape[1], n_ops,
                                    dtype=left_val.dtype, device=left_val.device)
            for i in range(n_ops):
                try:
                    v = apply_op(i, left_val, right_val, third_val, win)
                    all_outs[..., i] = nan_to_num_safe(v)
                except Exception:
                    all_outs[..., i] = nan_to_num_safe(left_val)

            probs = F.softmax(self.op_logits / tau_op, dim=0)
            raw = (all_outs * probs.unsqueeze(0).unsqueeze(0)).sum(dim=-1)
            output = _normalize(raw)

            gate_p = torch.sigmoid(self.gate_logit / tau_gate)
            merged = gate_p * _normalize(left_val) + (1 - gate_p) * output

            return _normalize(merged), probs


    class DiffAlphaTree(nn.Module):
        def __init__(self, depth=2, n_vars=N_VARS, n_ops=N_OPS):
            super().__init__()
            self.depth = depth
            self.n_leaves = 2 ** depth
            self.n_internal = self.n_leaves - 1

            scale = 0.5 / max(n_vars, 1)
            self.leaf_logits = nn.Parameter(
                torch.randn(self.n_leaves, n_vars) * scale
            )
            self.internal_nodes = nn.ModuleList(
                [DiffAlphaNode(n_ops) for _ in range(self.n_internal)]
            )

        def forward(self, var_tensors, tau_op=2.5, tau_var=2.5,
                    tau_window=1.0, tau_gate=4.0):
            var_probs = F.softmax(self.leaf_logits / tau_var, dim=1)
            var_stack = torch.stack(var_tensors, dim=-1)

            leaf_vals = []
            for i in range(self.n_leaves):
                p = var_probs[i].unsqueeze(0).unsqueeze(0)
                leaf_vals.append(_normalize(
                    nan_to_num_safe((var_stack * p).sum(dim=-1))
                ))

            level = leaf_vals[:]
            all_probs = []
            node_idx = 0

            while len(level) > 1:
                next_level = []
                for i in range(0, len(level), 2):
                    left = level[i]
                    right = level[i + 1] if i + 1 < len(level) else level[0]
                    extra_idx = min((i // 2) * 2 + 2, len(level) - 1)
                    third_val = level[extra_idx]

                    node = self.internal_nodes[node_idx]
                    out, probs = node(left, right, third_val,
                                      tau_op, tau_window, tau_gate)
                    all_probs.append(probs)
                    next_level.append(nan_to_num_safe(out))
                    node_idx += 1

                level = next_level

            out = nan_to_num_safe(level[0])
            return out, var_probs, all_probs

        def get_discrete_structure(self):
            with torch.no_grad():
                leaf_choices = self.leaf_logits.argmax(dim=1).tolist()
                node_op_idxs = []
                node_windows = []
                node_gates = []
                for node in self.internal_nodes:
                    op_idx = node.op_logits.argmax().item()
                    wv = logit_to_window(node.window_logit, MIN_WINDOW, MAX_WINDOW)
                    if torch.isnan(wv) or torch.isinf(wv):
                        wv = torch.tensor(20.0)
                    win = max(MIN_WINDOW, min(MAX_WINDOW, int(round(wv.item()))))
                    gate = (torch.sigmoid(node.gate_logit) > 0.5).item()
                    node_op_idxs.append(op_idx)
                    node_windows.append(win)
                    node_gates.append(gate)
            return leaf_choices, node_op_idxs, node_windows, node_gates

else:
    # ─── Stub classes when PyTorch is not installed ───────────────────
    class DiffAlphaNode:
        """Stub - PyTorch is required for differentiable alpha search."""
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch (torch) is required to use DiffAlphaNode. "
                "Install it with: pip install torch"
            )

    class DiffAlphaTree:
        """Stub - PyTorch is required for differentiable alpha search."""
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "PyTorch (torch) is required to use DiffAlphaTree. "
                "Install it with: pip install torch"
            )

    def finite_difference_grad(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("finite_difference_grad requires PyTorch")

    def apply_fd_grads(*args, **kwargs):  # type: ignore[no-redef]
        raise ImportError("apply_fd_grads requires PyTorch")
