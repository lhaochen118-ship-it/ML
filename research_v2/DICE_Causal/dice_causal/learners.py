"""Pluggable nuisance learners for DSITester. 'lgbm' (CPU default) or 'mlp' (PyTorch, GPU if available).
Group-additive constraint: f(x) = sum_g f_g(x[group_g]); the unconstrained fit uses one group with all columns.
The MLP uses the largest batch size that fits (common.batchsize ladder 512, 500, 450, ...), recorded in BATCH_LOG."""
import numpy as np
import lightgbm as lgb

LGB = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8,
           subsample_freq=1, colsample_bytree=1.0, num_threads=1, verbose=-1)
LGB_BASE = dict(LGB)
BATCH_LOG = []


def fit_lgbm(X, y, seed, groups=None):
    p = dict(LGB, random_state=seed)
    if groups is not None:
        p["interaction_constraints"] = groups
    return lgb.LGBMRegressor(**p).fit(X, y)


class _MLPModel:
    def __init__(self, net, mu, sd, ymu, ysd, device):
        self.net, self.mu, self.sd, self.ymu, self.ysd, self.device = net, mu, sd, ymu, ysd, device

    def predict(self, X):
        import torch
        with torch.inference_mode():
            Xt = torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.device)
            return self.net(Xt).float().cpu().numpy() * self.ysd + self.ymu


def _mlp_device():
    """Device of this process. Multi-GPU runs pin each worker to one GPU via CUDA_VISIBLE_DEVICES before torch
    is imported (see scripts/d3_run.py), so 'cuda' always means the worker's own GPU."""
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def fit_mlp(X, y, seed, groups=None, epochs=80, hidden=64, lr=2e-3):
    """Group-additive MLP: f(x) = sum_g tower_g(x[group_g]). All towers are evaluated in ONE batched einsum
    (block-structured weights, padded groups masked to zero) instead of a Python loop over towers.
    Data live on the device; permutations are drawn on the device; AdamW uses the fused CUDA kernel."""
    import torch
    from common.batchsize import fit_with_batch_fallback
    device = _mlp_device()
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    groups = groups or [list(range(X.shape[1]))]
    G, D = len(groups), max(len(g) for g in groups)
    idx = np.array([g + [g[0]] * (D - len(g)) for g in groups])          # (G, D) padded column ids
    mask = np.array([[1.0] * len(g) + [0.0] * (D - len(g)) for g in groups], dtype=np.float32)
    mu, sd = X.mean(0), X.std(0) + 1e-8; ymu, ysd = y.mean(), y.std() + 1e-8
    Xs = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=device)
    ys = torch.as_tensor((y - ymu) / ysd, dtype=torch.float32, device=device)

    class GroupAdditive(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("idx", torch.as_tensor(idx, device=device))
            self.register_buffer("mask", torch.as_tensor(mask, device=device).unsqueeze(-1))   # (G, D, 1)
            def p(*shape, fan):
                return torch.nn.Parameter((torch.rand(*shape, device=device) * 2 - 1) / fan ** 0.5)
            self.W1, self.b1 = p(G, D, hidden, fan=D), p(G, hidden, fan=D)
            self.W2, self.b2 = p(G, hidden, hidden, fan=hidden), p(G, hidden, fan=hidden)
            self.W3, self.b3 = p(G, hidden, 1, fan=hidden), p(G, 1, fan=hidden)

        def forward(self, x):
            xg = x[:, self.idx]                                                    # (B, G, D)
            h = torch.nn.functional.silu(torch.einsum("bgd,gdh->bgh", xg, self.W1 * self.mask) + self.b1)
            h = torch.nn.functional.silu(torch.einsum("bgh,ghk->bgk", h, self.W2) + self.b2)
            return (torch.einsum("bgh,gho->bgo", h, self.W3) + self.b3).sum(dim=(1, 2))

    def train(bs):
        torch.manual_seed(seed)
        net = GroupAdditive()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4, fused=(device == "cuda"))
        n = len(ys); gen = torch.Generator(device=device); gen.manual_seed(seed)
        for _ in range(epochs):
            perm = torch.randperm(n, device=device, generator=gen)
            for k in range(0, n, bs):
                b = perm[k:k + bs]
                loss = torch.nn.functional.mse_loss(net(Xs[b]), ys[b])
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        return net.eval()

    net, bs, tried = fit_with_batch_fallback(train, n_train=len(ys), log=lambda *_: None)
    BATCH_LOG.append(dict(n=len(ys), batch=bs, tried=tried, device=device))
    return _MLPModel(net, mu, sd, ymu, ysd, device)


class _LinPlus:
    """OLS on main effects (always inside the additive null class) + boosted residual."""
    def __init__(self, beta, booster):
        self.beta, self.booster = beta, booster

    def predict(self, X):
        return np.column_stack([np.ones(len(X)), X]) @ self.beta + self.booster.predict(X)


def fit_lgbm_lin(X, y, seed, groups=None):
    D = np.column_stack([np.ones(len(X)), X]); beta = np.linalg.lstsq(D, y, rcond=None)[0]
    return _LinPlus(beta, fit_lgbm(X, y - D @ beta, seed, groups))


def fit(learner, X, y, seed, groups=None):
    if learner == "lgbm":
        return fit_lgbm(X, y, seed, groups)
    if learner == "lgbm_lin":
        return fit_lgbm_lin(X, y, seed, groups)
    return fit_mlp(X, y, seed, groups)
