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
    def __init__(self, net, groups, mu, sd, ymu, ysd, device):
        self.net, self.groups, self.mu, self.sd, self.ymu, self.ysd, self.device = net, groups, mu, sd, ymu, ysd, device

    def predict(self, X):
        import torch
        with torch.no_grad():
            Xt = torch.as_tensor((X - self.mu) / self.sd, dtype=torch.float32, device=self.device)
            return self.net(Xt).cpu().numpy() * self.ysd + self.ymu


def fit_mlp(X, y, seed, groups=None, epochs=80, hidden=64, lr=2e-3):
    import torch, torch.nn as nn
    from common.batchsize import fit_with_batch_fallback
    device = "cuda" if torch.cuda.is_available() else "cpu"
    groups = groups or [list(range(X.shape[1]))]
    mu, sd = X.mean(0), X.std(0) + 1e-8; ymu, ysd = y.mean(), y.std() + 1e-8
    Xs = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=device)
    ys = torch.as_tensor((y - ymu) / ysd, dtype=torch.float32, device=device)

    class GroupAdditive(nn.Module):
        def __init__(self):
            super().__init__()
            self.idx = [torch.as_tensor(g, device=device) for g in groups]
            self.towers = nn.ModuleList([nn.Sequential(nn.Linear(len(g), hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                                                       nn.SiLU(), nn.Linear(hidden, 1)) for g in groups])

        def forward(self, x):
            return sum(t(x[:, i]).squeeze(-1) for t, i in zip(self.towers, self.idx))

    def train(bs):
        torch.manual_seed(seed)
        net = GroupAdditive().to(device); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        n = len(ys); g = torch.Generator(device="cpu").manual_seed(seed)
        for _ in range(epochs):
            perm = torch.randperm(n, generator=g).to(device)
            for k in range(0, n, bs):
                b = perm[k:k + bs]; opt.zero_grad()
                loss = ((net(Xs[b]) - ys[b]) ** 2).mean(); loss.backward(); opt.step()
        return net.eval()

    net, bs, tried = fit_with_batch_fallback(train, n_train=len(ys), log=lambda *_: None)
    BATCH_LOG.append(dict(n=len(ys), batch=bs, tried=tried, device=device))
    return _MLPModel(net, groups, mu, sd, ymu, ysd, device)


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
