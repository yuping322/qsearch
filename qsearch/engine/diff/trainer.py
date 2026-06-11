"""Two-stage trainer for DiffSearch — migrated from diff_alpha_poc/trainer.py."""
import logging
from copy import deepcopy

logger = logging.getLogger(__name__)

# BUG-AUDIT: defer all `import torch` (direct or via soft_ops / soft_tree
# submodules) so the lazy __getattr__ loader in
# qsearch.engine.diff.__init__ can reference this module on a torch-free
# host. Submodule imports that need torch are pulled in inside the
# methods that actually use them; bare `import torch` is at the top of
# every torch-using function. DEVICE / DTYPE are likewise resolved lazily
# via a small accessor (see _device() / _dtype() below) so this module's
# import does not trigger the torch import that config.__getattr__("DEVICE")
# would otherwise cause.

# NOTE: do NOT add top-level `from qsearch.engine.diff.soft_ops import …`
# or `from qsearch.engine.diff.soft_tree import …` here — those submodules
# `import torch` at module level, and that would defeat the lazy loader.

from .config import (
    CONSISTENCY_INTERVAL,
    HARDENING_ITERS,
    HARDENING_POWER,
    LAM_BINARITY_HARD,
    LAM_CONSISTENCY,
    LAM_ENTROPY_HARD,
    LAM_SPARSE,
    LR,
    N_VARS,
    PATIENCE_THRESHOLD,
    PLATEAU_RTOL,
    SEARCH_ITERS,
    TAU_HARD,
    TAU_SEARCH,
    TAU_WINDOW_HARD,
    TAU_WINDOW_SEARCH,
    TREE_DEPTH,
)

# BUG-FIX: gradient surrogate floor — prevents tau from going so low during
# hardening that softmax gradients become negligible.
# NOTE: this is a DiffSearch trainer-internal constant, not a factor-gate
# threshold, so it intentionally lives here rather than in
# qsearch/core/thresholds.py (SSOT is reserved for gate/quality values).
GRAD_TAU_FLOOR = 0.3

# BUG-FIX (2026-06-05): finite-difference fallback for autograd-NaN losses.
# When the surrogates' central path produces NaN (e.g. cs_rank sigmoid
# overflow on extreme inputs), we re-derive gradients via central
# differences instead of skipping the iteration. Threshold avoids
# firing on transient NaN: only after 3 consecutive NaN losses, and
# only before the 50-NaN "hard reset" branch above. FD is O(2P) where
# P = number of leaf params, so it stays bounded.
#
# R15 (2026-06-08): replaced the binary "skip | FD | hard-reset" ladder
# with a graduated ladder so transient NaN no longer wastes 1-2 steps
# before FD engages, and a long NaN streak no longer forfeits all progress
# at nan_count==50. The new ladder is parameterised by the
# ``nan_recovery_ladder`` / ``nan_ladder_*`` DiffSearchConfig fields; the
# constants below are the default ladder (overridable per-run).
FD_EPS = 1e-3
# nan_count → action. Indexes pair with NAN_LADDER_LR_MULT and
# NAN_LADDER_FD_EPS_MULT. Length must match the two multipliers below.
NAN_LADDER: tuple = (1, 2, 5, 10, 30, 50, 100)
# Per-tier lr multiplier applied to base lr (None entries skip lr change).
NAN_LADDER_LR_MULT: tuple = (None, None, 0.5, 0.1, 1.0, 0.1, 1.0)
# Per-tier FD step-size multiplier (None = no FD this tier).
NAN_LADDER_FD_EPS_MULT: tuple = (1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0)
# BUG-FIX: tier-6 (nan_count >= 50) keeps ``load_state_dict`` as a
# last-resort; tier-7 (>= 100) is "abort training, record it in history
# so P6 can skip the search rather than emit garbage".
NAN_LADDER_ABORT_THRESHOLD: int = 100
# Backwards-compat alias — R11 callers / older audit code may import
# ``FD_TRIGGER_AFTER`` directly. The new ladder fires on the FIRST NaN
# (tier 0), so the legacy "wait until the 3rd NaN" is no longer
# appropriate. Keep the symbol for import compat but it is unused
# inside ``train()``; see ``_nan_ladder_action`` below.
FD_TRIGGER_AFTER = 1


def _device():
    from .config import DEVICE
    return DEVICE


def _dtype():
    from .config import DTYPE
    return DTYPE


def batch_soft_rank(x, tau=1.0, chunk_size=64, mc_samples=None):
    import torch  # BUG-AUDIT: lazy import to keep module loadable without torch.
    T, N = x.shape
    if chunk_size >= N or (mc_samples is not None and mc_samples >= N):
        mc_samples = None

    if mc_samples is not None and mc_samples < N:
        mc_frac = min(1.0, mc_samples / N)
        soft_rank = torch.empty_like(x)
        for i in range(0, N, chunk_size):
            end = min(i + chunk_size, N)
            chunk = x[:, i:end]
            mc_k = max(int(chunk.shape[1] * mc_frac), min(10, chunk.shape[1]))
            idx = torch.randint(0, N, (mc_k,), device=x.device)
            sampled = x[:, idx]
            diff = chunk.unsqueeze(2) - sampled.unsqueeze(1)
            P = torch.sigmoid(diff / tau)
            soft_rank[:, i:end] = P.sum(dim=2) / mc_k
        return soft_rank

    if chunk_size >= N:
        diff = x.unsqueeze(1) - x.unsqueeze(2)
        P = torch.sigmoid(diff / tau)
        return P.sum(dim=2) / N

    soft_rank = torch.empty_like(x)
    for i in range(0, N, chunk_size):
        end = min(i + chunk_size, N)
        chunk = x[:, i:end]
        diff = chunk.unsqueeze(2) - x.unsqueeze(1)
        P = torch.sigmoid(diff / tau)
        soft_rank[:, i:end] = P.sum(dim=2) / N
    return soft_rank


def rank_ic(alpha, forward_ret, tau=1.0):
    import torch  # BUG-AUDIT: lazy import so the module is loadable without torch.
    T, N = alpha.shape
    if N < 5:
        return torch.tensor(0.0, device=alpha.device)
    rk_a = batch_soft_rank(alpha, tau)
    rk_r = batch_soft_rank(forward_ret, tau)
    ra = rk_a - rk_a.mean(dim=1, keepdim=True)
    rr = rk_r - rk_r.mean(dim=1, keepdim=True)
    num = (ra * rr).sum(dim=1)
    den = (ra.norm(dim=1) + 1e-10) * (rr.norm(dim=1) + 1e-10)
    ics = num / den
    return ics.mean()


def compute_loss(alpha, forward_ret, var_probs, node_probs_list,
                 lam_ent=0.0, lam_bin=0.0, lam_sparse=0.0,
                 lam_consistency=0.0, hard_ic=None, gate_logits=None, lam_gate=0.0,
                 ic_floor: float = 0.0, lam_ic_floor: float = 0.0):
    """Compute the DiffSearch training loss with optional regularizers.

    R15 (2026-06-08): added an L1 IC floor — a soft penalty that fires
    when ``|IC| < ic_floor`` to push the search out of the "all-zero,
    all-gates-off" basin that produces ``empty_snap``. The penalty is

        lam_ic_floor * max(0, ic_floor - |IC|)

    which is a hinge loss. Caller passes ``ic_floor=0.01`` and
    ``lam_ic_floor=0.1`` (the defaults; configurable via
    ``DiffSearchConfig.ic_floor`` / ``DiffSearchConfig.lam_ic_floor``).
    Activations are recorded by the caller (one increment per forward
    pass where the floor fires) into ``history['l1_floor_activations']``.
    The penalty is intentionally only additive on the ``total`` loss;
    ``data_loss`` / ``entropy`` / ``binarity`` / ``ic`` are returned
    unchanged so the P6 audit log can still compare apples to apples.
    """
    import torch  # BUG-AUDIT: lazy import so the module is loadable without torch.
    ic = rank_ic(alpha, forward_ret)

    entropy = torch.tensor(0.0, device=alpha.device)
    for p in node_probs_list:
        ent = -(p * (p + 1e-12).log()).sum()
        entropy = entropy + ent
    entropy = entropy / max(len(node_probs_list), 1)

    binarity = torch.tensor(0.0, device=alpha.device)
    if isinstance(var_probs, (list, tuple)):
        for p in var_probs:
            bin_ = (p * (1 - p)).mean()
            binarity = binarity + bin_
        binarity = binarity / max(len(var_probs), 1)
    else:
        binarity = (var_probs * (1 - var_probs)).mean()

    sparse_penalty = torch.tensor(0.0, device=alpha.device)
    if lam_sparse > 0:
        if isinstance(var_probs, (list, tuple)):
            for p in var_probs:
                sparse_penalty = sparse_penalty + p.mean()
            sparse_penalty = sparse_penalty / max(len(var_probs), 1)
        else:
            sparse_penalty = var_probs.mean()

    consistency = torch.tensor(0.0, device=ic.device)
    if lam_consistency > 0 and hard_ic is not None:
        consistency = (ic - hard_ic).abs()

    data_loss = -ic
    # R15: L1 IC floor. Only fires when the caller passes a non-zero
    # ``ic_floor`` AND ``lam_ic_floor`` (gating the penalty behind
    # ``lam_ic_floor > 0`` keeps the legacy call sites with default
    # 0.0 behaving exactly as before).
    ic_floor_penalty = torch.tensor(0.0, device=alpha.device)
    if ic_floor > 0.0 and lam_ic_floor > 0.0:
        ic_floor_penalty = lam_ic_floor * torch.clamp(
            ic_floor - ic.abs(), min=0.0,
        )
    total = (data_loss + lam_ent * entropy + lam_bin * binarity
             + lam_sparse * sparse_penalty
             + lam_consistency * consistency
             + ic_floor_penalty)
    return total, data_loss, entropy, binarity, ic


class TemperatureScheduler:
    def __init__(self, tau_search=TAU_SEARCH, tau_hard=TAU_HARD, power=HARDENING_POWER):
        self.tau_search = tau_search
        self.tau_hard = tau_hard
        self.power = power

    def get_tau(self, hard_step, total_hard_steps):
        if total_hard_steps <= 0:
            return self.tau_hard
        t = hard_step / max(total_hard_steps, 1)
        t_pow = t ** self.power
        return self.tau_search * (self.tau_hard / self.tau_search) ** t_pow


class DiffAlphaTrainer:
    def __init__(self, depth=TREE_DEPTH, n_vars=N_VARS, n_ops=None,
                 device=None, dtype=None):
        # BUG-AUDIT: defer torch-dependent submodule imports so this module
        # is importable on a torch-free host (the class definition itself
        # does not need torch; only instantiation does).
        if device is None:
            device = _device()
        if dtype is None:
            dtype = _dtype()
        if n_ops is None:
            from qsearch.engine.diff.soft_ops import N_OPS as _N_OPS
            n_ops = _N_OPS
        from qsearch.engine.diff.soft_tree import DiffAlphaTree as _DiffAlphaTree

        import torch  # used by .to(device) below
        self.device = device
        self.dtype = dtype
        self.tree = _DiffAlphaTree(depth=depth, n_vars=n_vars, n_ops=n_ops).to(device)
        self.temp_sched = TemperatureScheduler()
        # R15 (2026-06-08): the NaN-recovery ladder mutates these
        # across the train() loop. Initialise here so external
        # callers (and tests) can inspect a fresh trainer without
        # AttributeError. ``train()`` resets them on entry.
        self._best_state = None
        self._fd_recoveries = 0
        self._nan_count = 0
        self._nan_recovery_log = []
        # R15 (2026-06-08): L1 IC floor — push the search out of the
        # "all-zero, all-gates-off" basin. Default 0.01 / 0.1 (matches
        # the operational guidance in the R15 audit: any soft tree
        # with |IC| < 0.01 is almost certainly going to ``empty_snap``).
        # Overridable per-run via ``DiffSearchConfig.ic_floor`` /
        # ``DiffSearchConfig.lam_ic_floor`` (searcher.py reads these
        # and writes them to the trainer before calling ``train()``).
        self._ic_floor = 0.01
        self._lam_ic_floor = 0.1
        self._l1_floor_activations = 0

    def train(self, data_info, search_iters=SEARCH_ITERS,
              hardening_iters=HARDENING_ITERS, lr=LR,
              verbose=True):
        import torch  # BUG-AUDIT: lazy import to keep module loadable without torch.
        var_tensors = {k: v.to(self.device) for k, v in data_info['var_tensors'].items()}
        forward_ret = data_info['forward_returns'].to(self.device)

        from .config import VAR_NAMES
        var_list = [var_tensors[name] for name in VAR_NAMES]

        optimizer = torch.optim.Adam(self.tree.parameters(), lr=lr)

        history = {
            'iter': [], 'ic': [], 'data_loss': [], 'entropy': [], 'binarity': [],
            'tau_op': [], 'tau_var': [], 'tau_win': [],
        }

        best_ic = -float('inf')
        # R15 (2026-06-08): best_state / fd_recoveries / nan_count live on
        # self so the ``_nan_ladder_action`` method can mutate them across
        # the training loop. ``nan_recovery_log`` is the per-step audit
        # trail used by the P6 diagnostics and the R15 regression tests.
        self._best_state = None
        self._fd_recoveries = 0
        self._nan_count = 0
        self._nan_recovery_log: list[dict] = []
        # R15 (2026-06-08): reset the L1 IC floor activation counter so
        # a re-trained trainer reports a fresh count rather than the
        # one from the previous ``train()`` call.
        self._l1_floor_activations = 0
        plateau_counter = 0

        patience = max(100, int(search_iters * 0.2))

        phase = 'search'
        hard_step = 0

        def snapshot():
            return {k: v.clone() for k, v in self.tree.state_dict().items()}

        total_iters = search_iters + hardening_iters

        for it in range(1, total_iters + 1):
            if phase == 'search':
                if it > search_iters or (
                    plateau_counter >= patience and best_ic > PATIENCE_THRESHOLD
                ):
                    phase = 'hardening'
                    hard_step = 0
                    if self._best_state is not None:
                        self.tree.load_state_dict(self._best_state)
                        optimizer = torch.optim.Adam(self.tree.parameters(), lr=lr)
                    if verbose:
                        logger.info(f"  HARDENING phase start (iter {it})")

            if phase == 'search':
                tau_op = TAU_SEARCH
                tau_var = TAU_SEARCH
                tau_window = TAU_WINDOW_SEARCH
                lam_ent = 0.0
                lam_bin = 0.0
                lam_sp = LAM_SPARSE
                lr_mult = 1.0
            else:
                tau_op = self.temp_sched.get_tau(hard_step, hardening_iters)
                tau_var = self.temp_sched.get_tau(hard_step, hardening_iters)
                tau_window = TAU_WINDOW_SEARCH * \
                    (TAU_WINDOW_HARD / TAU_WINDOW_SEARCH) ** \
                    ((hard_step / max(hardening_iters, 1)) ** HARDENING_POWER)
                lam_ent = (hard_step / max(hardening_iters, 1)) * LAM_ENTROPY_HARD
                lam_bin = (hard_step / max(hardening_iters, 1)) * LAM_BINARITY_HARD
                lam_sp = LAM_SPARSE * \
                    max(0, 1 - hard_step / max(hardening_iters, 1))
                lr_mult = max(0.05, (1.0 - hard_step / max(hardening_iters, 1)) ** 2)
                hard_step = hard_step + 1

            optimizer.param_groups[0]['lr'] = lr * lr_mult
            optimizer.zero_grad()

            # BUG-FIX: gradient surrogate — keep tau above a floor during hardening
            # so op/var softmax stays differentiable (the actual tau schedule runs
            # the forward pass; this only affects the backward pass signature).
            _grad_tau_op = tau_op if phase == 'search' else max(tau_op, GRAD_TAU_FLOOR)
            _grad_tau_var = tau_var if phase == 'search' else max(tau_var, GRAD_TAU_FLOOR)
            alpha, var_probs, node_probs_list = self.tree(
                var_list,
                tau_op=_grad_tau_op,
                tau_var=_grad_tau_var,
                tau_window=tau_window,
                tau_gate=_grad_tau_op,
            )

            hard_ic_val = None
            if phase == 'hardening' and (hard_step % max(CONSISTENCY_INTERVAL, 1) == 0):
                with torch.no_grad():
                    alpha_h, _, _ = self.tree(
                        var_list, tau_op=TAU_HARD, tau_var=TAU_HARD,
                        tau_window=TAU_WINDOW_HARD, tau_gate=TAU_HARD,
                    )
                    hard_ic_val = rank_ic(alpha_h, forward_ret)

            # R15 (2026-06-08): L1 IC floor — push the search out of the
            # "all-zero, all-gates-off" basin. ``ic_floor`` / ``lam_ic_floor``
            # are configurable via ``DiffSearchConfig`` and default to
            # (0.01, 0.1). The floor only fires in 'search' phase
            # (hardening already has its own consistency regulariser)
            # and the activation count is logged to history for the P6
            # audit.
            total, data_loss, entropy, binarity, ic = compute_loss(
                alpha, forward_ret, var_probs, node_probs_list,
                lam_ent=lam_ent, lam_bin=lam_bin,
                lam_sparse=lam_sp,
                lam_consistency=LAM_CONSISTENCY if phase == 'hardening' else 0.0,
                hard_ic=hard_ic_val,
                ic_floor=getattr(self, '_ic_floor', 0.0),
                lam_ic_floor=(getattr(self, '_lam_ic_floor', 0.0) if phase == 'search' else 0.0),
            )
            if phase == 'search' and abs(ic.item()) < getattr(self, '_ic_floor', 0.0):
                self._l1_floor_activations = getattr(self, '_l1_floor_activations', 0) + 1

            # BUG-FIX: early NaN/inf detection on alpha — skip before loss computation
            # so gradients don't corrupt the optimizer state.
            if alpha.isnan().any() or alpha.isinf().any():
                self._nan_count += 1
                optimizer = self._nan_ladder_action(
                    optimizer, lr, lr_mult, history, var_list,
                    forward_ret, _grad_tau_op, _grad_tau_var,
                    tau_window, "alpha_nonfinite",
                )
                if self._nan_count >= NAN_LADDER_ABORT_THRESHOLD:
                    break
                continue

            if not torch.isfinite(total):
                self._nan_count += 1
                optimizer = self._nan_ladder_action(
                    optimizer, lr, lr_mult, history, var_list,
                    forward_ret, _grad_tau_op, _grad_tau_var,
                    tau_window, "loss_nonfinite",
                )
                if self._nan_count >= NAN_LADDER_ABORT_THRESHOLD:
                    break
                continue
            self._nan_count = 0

            total.backward()
            torch.nn.utils.clip_grad_norm_(self.tree.parameters(), 5.0)
            optimizer.step()

            ic_val = ic.item()
            if ic_val > best_ic:
                rel_imp = (ic_val - best_ic) / max(abs(best_ic), 1e-10)
                best_ic = ic_val
                self._best_state = snapshot()
                plateau_counter = 0 if rel_imp > PLATEAU_RTOL else plateau_counter + 1
            else:
                plateau_counter = plateau_counter + 1

            history['iter'].append(it)
            history['ic'].append(ic_val)
            history['data_loss'].append(data_loss.item())
            history['entropy'].append(entropy.item())
            history['binarity'].append(binarity.item())
            history['tau_op'].append(tau_op)
            history['tau_var'].append(tau_var)
            history['tau_win'].append(tau_window)

            if it % 200 == 0 and verbose:
                tag = ' [H]' if phase == 'hardening' else ''
                logger.info(
                    f"  iter={it:5d}  IC={ic_val:+.4f}  "
                    f"loss={data_loss.item():.4f}  "
                    f"ent={entropy.item():.4f}  "
                    f"bin={binarity.item():.4f}  "
                    f"tau_op={tau_op:.3f}  tau_w={tau_window:.2f}{tag}"
                )

        if self._best_state is not None:
            self.tree.load_state_dict(self._best_state)
        history['best_ic'] = best_ic
        # BUG-FIX (2026-06-05): surface FD recovery count in history so
        # P6 diagnostics and audit reports can spot diff trees that
        # routinely needed numerical gradients (a sign the surrogate
        # path is unstable for that seed).
        history['fd_recoveries'] = self._fd_recoveries
        # R15 (2026-06-08): per-step audit log of the NaN-recovery ladder.
        # P6 reads this to flag trees that hit tier >= 5 (load_state_dict
        # rollback) — a strong signal the seed is genuinely incompatible
        # with the soft tree, not just an FD-friendly transient.
        history['nan_recovery_log'] = self._nan_recovery_log
        # R15 (2026-06-08): L1 IC floor activation count. P6 reads this
        # to spot seeds that needed the soft-penalty rescue — usually
        # a sign the seed was too weak to bootstrap off, not a real
        # alpha signal. >50 activations in a 5000-iter run is a red
        # flag for the theme generator.
        history['l1_floor_activations'] = self._l1_floor_activations
        if verbose:
            logger.info(
                f"  Training complete. Best IC = {best_ic:+.4f} "
                f"(FD recoveries: {self._fd_recoveries}, "
                f"L1 floor activations: {self._l1_floor_activations})"
            )
        return history

    def _nan_ladder_action(
        self,
        optimizer,
        lr: float,
        lr_mult: float,
        history: dict,
        var_list: list,
        forward_ret,
        grad_tau_op: float,
        grad_tau_var: float,
        tau_window: float,
        trigger: str,
    ):
        """Apply the R15 NaN-recovery ladder for a single non-finite step.

        Returns the (possibly replaced) optimizer — callers must use the
        return value because tiers 4+ rebuild it.

        Tier mapping (driven by NAN_LADDER / NAN_LADDER_LR_MULT /
        NAN_LADDER_FD_EPS_MULT at module scope; default 7 tiers):

        | tier | nan_count            | action                                   |
        |------|----------------------|------------------------------------------|
        | 0    | 1                    | FD with eps = FD_EPS                     |
        | 1    | 2-4                  | FD with eps = 2 * FD_EPS                 |
        | 2    | 5-9                  | FD + lr *= 0.5                           |
        | 3    | 10-29                | FD + lr *= 0.1                           |
        | 4    | 30-49                | load_state_dict(best), reset optimizer   |
        | 5    | 50-99                | load_state_dict(best), optimizer lr *= 0.1 |
        | 6    | >= 100 (ABORT)       | break out of train() loop (caller side)  |

        Every step appends a structured entry to ``self._nan_recovery_log``
        (P6 audit) and increments ``self._fd_recoveries`` whenever FD
        actually fired. ``nan_count`` itself is reset to 0 after each
        successful recovery so a transient streak doesn't poison the
        tier mapping.
        """
        import torch  # BUG-AUDIT: keep import local for torch-free hosts.
        from qsearch.engine.diff.soft_tree import (
            finite_difference_grad, apply_fd_grads,
        )

        nc = self._nan_count
        # Find the highest tier whose threshold is <= nc.
        tier = -1
        for i, thr in enumerate(NAN_LADDER):
            if nc >= thr:
                tier = i
        log_entry: dict = {
            'iter': len(history.get('iter', [])),
            'nan_count': nc,
            'tier': tier,
            'trigger': trigger,
            'action': '',
        }

        if tier < 0:
            log_entry['action'] = 'no_op'
            self._nan_recovery_log.append(log_entry)
            return optimizer

        action = 'fd'
        new_eps_mult = NAN_LADDER_FD_EPS_MULT[tier]
        lr_adj = NAN_LADDER_LR_MULT[tier]

        if tier >= 4:
            # Tiers 4-5: rollback to best_state and rebuild optimizer.
            action = 'rollback'
            if self._best_state is not None:
                self.tree.load_state_dict(self._best_state)
            new_lr = lr * (lr_adj if lr_adj is not None else lr_mult)
            optimizer = torch.optim.Adam(self.tree.parameters(), lr=new_lr)
            log_entry['action'] = action
            log_entry['new_lr'] = new_lr
            self._nan_recovery_log.append(log_entry)
            # Reset nan_count: a fresh optimizer is a new attempt; if it
            # goes NaN again, the ladder re-engages from tier 0.
            self._nan_count = 0
            return optimizer

        # Tiers 0-3: FD recovery with optional lr adjustment.
        if lr_adj is not None:
            for pg in optimizer.param_groups:
                pg['lr'] = pg['lr'] * lr_adj
            log_entry['lr_mult_applied'] = lr_adj

        fd_eps = FD_EPS * new_eps_mult
        try:
            def _fd_loss_fn(t, v):
                a, _, _ = t(
                    v, tau_op=grad_tau_op,
                    tau_var=grad_tau_var,
                    tau_window=tau_window,
                    tau_gate=grad_tau_op,
                )
                return rank_ic(a, forward_ret)
            fd_grads = finite_difference_grad(
                self.tree, var_list, _fd_loss_fn, eps=fd_eps,
            )
            apply_fd_grads(self.tree, fd_grads)
            torch.nn.utils.clip_grad_norm_(self.tree.parameters(), 5.0)
            optimizer.step()
            self._fd_recoveries += 1
            log_entry['action'] = action
            log_entry['fd_eps'] = fd_eps
            log_entry['fd_recovery_id'] = self._fd_recoveries
            self._nan_recovery_log.append(log_entry)
            logger.info(
                "[DiffSearch] FD recovery tier=%d nan_count=%d eps=%.2e fd_id=%d",
                tier, nc, fd_eps, self._fd_recoveries,
            )
            # Reset nan_count on a successful FD step so a transient
            # streak doesn't burn through the ladder.
            self._nan_count = 0
        except Exception as _fd_err:
            log_entry['action'] = 'fd_failed'
            log_entry['error'] = str(_fd_err)
            self._nan_recovery_log.append(log_entry)
            logger.warning("[DiffSearch] FD fallback failed: %s", _fd_err)
        return optimizer
