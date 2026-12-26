"""Comparators for the locked flight-delay experiment."""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.special import expit
from sklearn.tree import DecisionTreeClassifier

SEED = 2718
THREADS = int(os.environ.get("FLIGHT_THREADS", "4"))


def forest(x, y, params, search):
    count = 48 if search else 300

    def tree(seed):
        idx = np.random.default_rng(seed).integers(0, len(y), size=120000)
        return DecisionTreeClassifier(**params, max_features="sqrt", random_state=seed).fit(
            x[idx], y[idx]
        )

    with ThreadPoolExecutor(THREADS) as pool:
        return list(pool.map(tree, range(SEED, SEED + count)))


def neural(width, params):
    import torch
    from torch import nn

    return nn.Sequential(
        nn.Linear(width, params["hidden_units"]),
        nn.ReLU(),
        nn.Dropout(params["dropout"]),
        nn.Linear(params["hidden_units"], 1),
    ).cuda()


def standard(x):
    # Continuous columns precede the masks and the fit-only carrier indicators.
    n = 7 if x.shape[1] < 35 else 14
    mu = x[:, :n].mean(0, dtype=np.float64).astype(np.float32)
    scale = x[:, :n].std(0, dtype=np.float64).astype(np.float32)
    scale[scale == 0] = 1
    return mu, scale


def mlp(x, y, params):
    import torch

    torch.manual_seed(SEED)
    torch.cuda.empty_cache()
    mu, scale = standard(x)
    net = neural(x.shape[1], params)
    data = torch.as_tensor(np.ascontiguousarray(x), device="cuda")
    data[:, : len(mu)].sub_(torch.as_tensor(mu, device="cuda")).div_(
        torch.as_tensor(scale, device="cuda")
    )
    target = torch.tensor(y, dtype=torch.float32, device="cuda")
    opt = torch.optim.Adam(net.parameters(), lr=0.001, fused=True, capturable=True)

    def step(batch):
        opt.zero_grad(set_to_none=True)
        logits = net(data[batch]).flatten()
        torch.nn.functional.binary_cross_entropy_with_logits(logits, target[batch]).backward()
        opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        idx = torch.empty(1024, device="cuda", dtype=torch.long)
        for epoch in range(20):
            for j, batch in enumerate(torch.randperm(len(y), device="cuda").split(1024)):
                if len(batch) != 1024 or (not epoch and j < 5):
                    step(batch)
                else:
                    idx.copy_(batch)
                    if not epoch and j == 5:
                        with torch.cuda.graph(graph, stream=stream):
                            step(idx)
                    graph.replay()
    stream.synchronize()
    return dict(params=params, mu=mu, scale=scale, state=net.cpu().state_dict())


def design(x, model):
    import torch

    n = len(model["mu"])
    a = torch.tensor(np.ascontiguousarray(x), device="cuda")
    z = (a[:, :n] - torch.as_tensor(model["mu"], device="cuda")) / torch.as_tensor(
        model["scale"], device="cuda"
    )
    k = model["k"]
    if k:
        lo = torch.as_tensor(model["lo"], device="cuda")
        hi = torch.as_tensor(model["hi"], device="cuda")
        t = ((z - lo) / (hi - lo).clamp_min(1e-6)).clamp(0, 1) * (k - 3)
        i = t.floor().long().clamp(max=k - 4)
        u = t - i
        basis = (
            torch.stack(
                [(1 - u) ** 3, 4 - 6 * u * u + 3 * u**3, 1 + 3 * u + 3 * u * u - 3 * u**3, u**3],
                dim=2,
            )
            / 6
        )
        b = a.new_zeros((len(a), n, k))
        b.scatter_(2, i.unsqueeze(2) + torch.arange(4, device="cuda"), basis)
        z = b[:, :, 1:].reshape(len(a), -1)
    return torch.cat((torch.ones((len(x), 1), device="cuda"), z, a[:, n:]), dim=1)


def additive(x, y, params):
    import torch

    torch.cuda.empty_cache()
    mu, scale = standard(x)
    n = len(mu)
    k = params.get("basis_size", 0)
    state = dict(
        mu=mu,
        scale=scale,
        k=k,
        lo=(x[:, :n].min(0) - mu) / scale,
        hi=(x[:, :n].max(0) - mu) / scale,
    )
    width = 1 + x.shape[1] + n * (k - 2) if k else 1 + x.shape[1]
    penalty = np.eye(width) * (1e-5 if k else 1 / params["C"])
    penalty[0, 0] = 0
    if k:
        D = np.diff(np.eye(k), n=2, axis=0)[:, 1:]
        for j in range(n):
            sl = slice(1 + j * (k - 1), 1 + (j + 1) * (k - 1))
            penalty[sl, sl] += params["penalty"] * (D.T @ D)
    # Block IRLS with double-precision accumulators avoids an N by p host matrix.
    beta = np.zeros(width)
    beta[0] = np.log(y.mean() / (1 - y.mean()))
    cache = []
    size = 350000
    if len(x) * width * 4 < 5500000000:
        cache = [design(x[i : i + size], state) for i in range(0, len(x), size)]
    target = torch.tensor(y, device="cuda", dtype=torch.float64)
    for it in range(30):
        grad = -penalty @ beta
        hess = penalty.copy()
        b = torch.as_tensor(beta, device="cuda")
        for j, i in enumerate(range(0, len(x), size)):
            a = (cache[j] if cache else design(x[i : i + size], state)).double()
            p = torch.sigmoid(a @ b)
            grad += (a.T @ (target[i : i + size] - p)).cpu().numpy()
            hess += (a.T @ (a * (p * (1 - p))[:, None])).cpu().numpy()
        update = np.linalg.solve(hess, grad)
        beta += update
        if grad @ update < 1e-6:
            break
    else:
        raise ArithmeticError("Penalized logistic IRLS failed to converge")
    state.update(beta=beta, iterations=it + 1)
    return state


def fit(alg, x, y, params, search):
    if alg == "RandomForest":
        return forest(x, y, params, search)
    if alg == "MLP":
        return mlp(x, y, params)
    if alg in ("GAM", "LogisticRegression"):
        return additive(x, y, params)
    if alg == "CatBoost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(
            **params,
            iterations=400,
            random_seed=SEED,
            verbose=False,
            thread_count=THREADS,
            allow_writing_files=False,
            task_type="GPU",
            devices="0",
            gpu_ram_part=0.18,
            grow_policy="SymmetricTree"
        ).fit(x, y, cat_features=["carrier"])
    raise ValueError(alg)


def score(alg, model, x):
    if alg == "RandomForest":

        def block(i):
            z = np.ascontiguousarray(x[i : i + 100000])
            return sum(tree.predict_proba(z, check_input=False)[:, 1] for tree in model) / len(
                model
            )

        with ThreadPoolExecutor(THREADS) as pool:
            return np.concatenate(list(pool.map(block, range(0, len(x), 100000))))
    if alg == "CatBoost":
        return model.predict_proba(x, thread_count=THREADS)[:, 1]
    import torch

    if alg == "MLP":
        net = neural(x.shape[1], model["params"])
        net.load_state_dict(model["state"])
        net.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), 200000):
            z = x[i : i + 200000]
            if alg == "MLP":
                a = torch.tensor(np.ascontiguousarray(z), device="cuda")
                n = len(model["mu"])
                a[:, :n].sub_(torch.as_tensor(model["mu"], device="cuda")).div_(
                    torch.as_tensor(model["scale"], device="cuda")
                )
                logits = net(a).flatten()
            else:
                logits = design(z, model).double() @ torch.as_tensor(model["beta"], device="cuda")
            preds.append(logits.cpu().numpy())
    return expit(np.concatenate(preds).astype(float))
