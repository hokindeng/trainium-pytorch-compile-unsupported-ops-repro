"""Operator probe: the same small function on CPU, on the neuron device in eager mode and under
torch.compile(backend="neuron"), forward and backward.

    python op_probe.py                 # every operator
    python op_probe.py 0/8             # shard 0 of 8 (to run several processes on different cores)
    python op_probe.py diagonal pdist  # only the named operators

Prints one JSON line per operator and a table at the end.
"""
import json
import re
import sys

import torch
import torch.nn.functional as F
import torch_neuronx  # noqa: F401

def versions():
    import importlib.metadata as md
    import platform

    found = []
    for n in ("torch", "torch-neuronx", "neuronx-cc"):
        try:
            found.append(f"{n} {md.version(n)}")
        except md.PackageNotFoundError:
            pass
    return ", ".join(found) + f", Python {platform.python_version()}"

G = torch.Generator().manual_seed(0)
X = torch.randn(8, 16, generator=G)  # generic matrix
A = X @ X.T / 16 + torch.eye(8)  # symmetric positive definite, 8x8
IMG = torch.randn(2, 4, 14, 14, generator=G)
IDX = torch.randint(0, 8, (8, 4), generator=G)
PERM = torch.stack([torch.randperm(16, generator=G)[:4] for _ in range(8)])  # unique per row
ROWS = torch.randperm(8, generator=G)
LAB = torch.randint(0, 16, (8,), generator=G)
P = torch.rand(8, 16, generator=G)

def _assign_diag(a):
    out = a.clone()
    i = torch.arange(a.size(0), device=a.device)
    out[i, i] = 0.0
    return out


def _bool_mask_index_put(n, device):
    i = torch.arange(n, device=device)
    mask = torch.zeros(n, n, dtype=torch.bool, device=device)
    mask[i, i] = True
    return mask


# name -> (inputs, function, differentiable)
OPS = {
    # --- matrix structure
    "diagonal": ((A,), lambda a: torch.diagonal(a), True),
    "diagonal_dims": ((A.expand(2, 8, 8),), lambda a: a.diagonal(dim1=-2, dim2=-1), True),
    "diag": ((A,), lambda a: torch.diag(a), True),
    "diag_embed": ((X,), lambda x: torch.diag_embed(x[0]), True),
    "trace": ((A,), lambda a: torch.trace(a), True),
    "tril": ((A,), lambda a: torch.tril(a), True),
    "triu_1": ((A,), lambda a: torch.triu(a, diagonal=1), True),
    "eye_mask": ((A,), lambda a: a * torch.eye(8, device=a.device), True),
    "off_diagonal_view": ((A,), lambda a: a.flatten()[:-1].view(7, 9)[:, 1:].flatten(), True),
    "fill_diagonal_": ((A,), lambda a: a.clone().fill_diagonal_(0.0), True),
    "barlow_on_diag": ((X,), lambda x: (torch.diagonal(x.T @ x / 8) - 1).pow(2).sum(), True),
    "diagonal_of_product": ((X,), lambda x: torch.diagonal(x @ x.T), True),
    "diagonal_method_of_product": ((X,), lambda x: (x @ x.T).diagonal(), True),
    "diagonal_batched_sum_reciprocal": ((X,), lambda x: (x @ x.T).expand(2, 8, 8).diagonal(dim1=1, dim2=2).sum(-1).reciprocal(), True),
    "diag_forward_only": ((A,), lambda a: torch.diag(a), False),
    "bool_mask_index_put": ((A,), lambda a: a.masked_fill(_bool_mask_index_put(8, a.device), -torch.inf).logsumexp(dim=-1), True),
    # --- distances
    "pdist": ((X,), lambda x: torch.pdist(x, p=2), True),
    "cdist": ((X,), lambda x: torch.cdist(x, x[:4]), True),
    "cosine_similarity": ((X,), lambda x: F.cosine_similarity(x[:, None], x[None], dim=-1), True),
    "normalize": ((X,), lambda x: F.normalize(x, dim=-1), True),
    # --- linear algebra
    "linalg.eigh": ((A,), lambda a: torch.linalg.eigh(a).eigenvalues, True),
    "linalg.eigvalsh": ((A,), lambda a: torch.linalg.eigvalsh(a), True),
    "linalg.svd": ((X,), lambda x: torch.linalg.svd(x, full_matrices=False).S, True),
    "linalg.svdvals": ((X,), lambda x: torch.linalg.svdvals(x), True),
    "linalg.qr": ((X.T,), lambda x: torch.linalg.qr(x).R.abs(), True),
    "linalg.cholesky": ((A,), lambda a: torch.linalg.cholesky(a), True),
    "linalg.inv": ((A,), lambda a: torch.linalg.inv(a), True),
    "linalg.solve": ((A, X), lambda a, x: torch.linalg.solve(a, x), True),
    "linalg.det": ((A,), lambda a: torch.linalg.det(a), True),
    "linalg.slogdet": ((A,), lambda a: torch.linalg.slogdet(a).logabsdet, True),
    "logdet": ((A,), lambda a: torch.logdet(a), True),
    "linalg.pinv": ((X,), lambda x: torch.linalg.pinv(x), True),
    "linalg.matrix_norm_nuc": ((X,), lambda x: torch.linalg.matrix_norm(x, ord="nuc"), True),
    "linalg.matrix_norm_fro": ((X,), lambda x: torch.linalg.matrix_norm(x), True),
    "linalg.vector_norm": ((X,), lambda x: torch.linalg.vector_norm(x, dim=-1), True),
    "matrix_exp": ((A,), lambda a: torch.matrix_exp(a / 8), True),
    "linalg.eigh_forward_only": ((A,), lambda a: torch.linalg.eigh(a).eigenvalues, False),
    "linalg.svdvals_forward_only": ((X,), lambda x: torch.linalg.svdvals(x), False),
    "linalg.cholesky_forward_only": ((A,), lambda a: torch.linalg.cholesky(a), False),
    "linalg.inv_forward_only": ((A,), lambda a: torch.linalg.inv(a), False),
    "linalg.det_forward_only": ((A,), lambda a: torch.linalg.det(a), False),
    "pdist_forward_only": ((X,), lambda x: torch.pdist(x, p=2), False),
    "cdist_forward_only": ((X,), lambda x: torch.cdist(x, x[:4]), False),
    "linalg.eigvalsh_forward_only": ((A,), lambda a: torch.linalg.eigvalsh(a), False),
    "linalg.svd_forward_only": ((X,), lambda x: torch.linalg.svd(x, full_matrices=False).S, False),
    "linalg.qr_forward_only": ((X,), lambda x: torch.linalg.qr(x).R, False),
    "linalg.solve_forward_only": ((A, X), lambda a, x: torch.linalg.solve(a, x), False),
    "linalg.slogdet_forward_only": ((A,), lambda a: torch.linalg.slogdet(a).logabsdet, False),
    "logdet_forward_only": ((A,), lambda a: torch.logdet(a), False),
    "linalg.matrix_norm_nuc_forward_only": ((X,), lambda x: torch.linalg.matrix_norm(x, ord="nuc"), False),
    "diagonal_of_product_forward_only": ((X,), lambda x: torch.diagonal(x @ x.T), False),
    "diagonal_of_product_einsum": ((X,), lambda x: torch.einsum("ii->i", x @ x.T), True),
    "diagonal_of_product_eye_mask": ((X,), lambda x: ((x @ x.T) * torch.eye(8, device=x.device)).sum(-1), True),
    "interp_bicubic_aa_forward_only": ((IMG,), lambda t: F.interpolate(t, size=(7, 7), mode="bicubic", antialias=True), False),
    "fft_rfft_forward_only": ((X,), lambda x: torch.fft.rfft(x).abs(), False),
    # --- random draws inside the function (results made independent of the drawn values)
    "randperm_then_sort": ((X,), lambda x: x[torch.randperm(8, device=x.device)].sort(dim=0).values, False),
    "randperm_then_sum": ((X,), lambda x: x[torch.randperm(8, device=x.device)].sum(0), True),
    "rand_shape": ((X,), lambda x: (torch.rand(8, 16, device=x.device) < 2).float() * x, True),
    "randn_like_zero_scale": ((X,), lambda x: x + 0.0 * torch.randn_like(x), True),
    "bernoulli_shape": ((P,), lambda p: torch.bernoulli(p) * 0 + p, False),
    "multinomial_shape": ((P,), lambda p: torch.multinomial(p, 4).float() * 0 + p[:, :4], False),
    "dropout_p0": ((X,), lambda x: F.dropout(x, 0.0, training=True), True),
    "einsum": ((X,), lambda x: torch.einsum("id,jd->ij", x, x), True),
    "kron": ((X,), lambda x: torch.kron(x[:2, :2], x[:2, :2]), True),
    # --- sorting and selection
    "sort": ((X,), lambda x: torch.sort(x, dim=-1).values, True),
    "argsort": ((X,), lambda x: torch.argsort(x, dim=-1), False),
    "topk": ((X,), lambda x: torch.topk(x, 4, dim=-1).values, True),
    "topk_indices": ((X,), lambda x: torch.topk(x, 4, dim=-1).indices, False),
    "kthvalue": ((X,), lambda x: torch.kthvalue(x, 3, dim=-1).values, True),
    "median": ((X,), lambda x: torch.median(x, dim=-1).values, True),
    "quantile": ((X,), lambda x: torch.quantile(x, 0.3, dim=-1), True),
    "quantile_forward_only": ((X,), lambda x: torch.quantile(x, 0.3, dim=-1), False),
    "quantile_median": ((X,), lambda x: torch.quantile(x, 0.5, dim=-1), False),
    "quantile_flat": ((X,), lambda x: torch.quantile(x.flatten(), 0.3), False),
    "nanquantile": ((X,), lambda x: torch.nanquantile(x, 0.3, dim=-1), False),
    "max_argmax": ((X,), lambda x: x.argmax(dim=-1), False),
    "cumsum": ((X,), lambda x: torch.cumsum(x, dim=-1), True),
    "cumprod": ((X,), lambda x: torch.cumprod(x / 2, dim=-1), True),
    "logcumsumexp": ((X,), lambda x: torch.logcumsumexp(x, dim=-1), True),
    "flip": ((X,), lambda x: torch.flip(x, dims=(1,)), True),
    "roll": ((X,), lambda x: torch.roll(x, 3, dims=1), True),
    "unique": ((IDX,), lambda i: torch.unique(i), False),
    "nonzero": ((X,), lambda x: torch.nonzero(x > 0), False),
    "masked_select": ((X,), lambda x: torch.masked_select(x, x > 0), True),
    "bool_index": ((X,), lambda x: x[x[:, 0] > 0], True),
    "bincount": ((IDX,), lambda i: torch.bincount(i.flatten(), minlength=8), False),
    "searchsorted": ((X,), lambda x: torch.searchsorted(torch.sort(x[0]).values, x[1]), False),
    # --- indexing
    "gather": ((X, IDX), lambda x, i: torch.gather(x, 1, i), True),
    "scatter": ((X, PERM), lambda x, i: torch.zeros_like(x).scatter(1, i, x[:, :4]), True),
    "scatter_add": ((X, IDX), lambda x, i: torch.zeros_like(x).scatter_add(1, i, x[:, :4]), True),
    "scatter_reduce_amax": ((X, IDX), lambda x, i: torch.zeros_like(x).scatter_reduce(1, i, x[:, :4], reduce="amax"), True),
    "index_select": ((X, IDX), lambda x, i: torch.index_select(x, 0, i[:, 0]), True),
    "index_put": ((X, ROWS), lambda x, i: x.index_put((i,), x * 2), True),
    "index_put_accumulate": ((X, IDX), lambda x, i: x.index_put((i[:, 0],), x * 2, accumulate=True), True),
    "index_assign_2d": ((A,), lambda a: _assign_diag(a), True),
    "advanced_index": ((X, IDX), lambda x, i: x[torch.arange(8, device=x.device), i[:, 0]], True),
    "masked_fill_inf": ((A,), lambda a: a.masked_fill(torch.eye(8, device=a.device, dtype=torch.bool), -torch.inf).logsumexp(dim=-1), True),
    "where": ((X,), lambda x: torch.where(x > 0, x, x * 0.1), True),
    "one_hot": ((LAB,), lambda t: F.one_hot(t, 16).float(), False),
    # --- losses
    "logsumexp": ((X,), lambda x: torch.logsumexp(x, dim=-1), True),
    "log_softmax": ((X,), lambda x: F.log_softmax(x, dim=-1), True),
    "cross_entropy": ((X, LAB), lambda x, t: F.cross_entropy(x, t), True),
    "cross_entropy_smooth": ((X, LAB), lambda x, t: F.cross_entropy(x, t, label_smoothing=0.1), True),
    "cross_entropy_soft": ((X, P), lambda x, p: F.cross_entropy(x, p.softmax(-1)), True),
    "nll_loss": ((X, LAB), lambda x, t: F.nll_loss(F.log_softmax(x, -1), t), True),
    "kl_div": ((X, P), lambda x, p: F.kl_div(F.log_softmax(x, -1), p.softmax(-1), reduction="batchmean"), True),
    "bce_with_logits": ((X, P), lambda x, p: F.binary_cross_entropy_with_logits(x, p), True),
    "smooth_l1": ((X, P), lambda x, p: F.smooth_l1_loss(x, p), True),
    "infonce_8x8": ((A,), lambda a: F.cross_entropy(a / 0.5, torch.arange(8, device=a.device)), True),
    # --- images
    "interp_bilinear": ((IMG,), lambda t: F.interpolate(t, size=(6, 6), mode="bilinear"), True),
    "interp_bilinear_aa": ((IMG,), lambda t: F.interpolate(t, size=(6, 6), mode="bilinear", antialias=True), True),
    "interp_bicubic": ((IMG,), lambda t: F.interpolate(t, size=(6, 6), mode="bicubic"), True),
    "interp_bicubic_aa": ((IMG,), lambda t: F.interpolate(t, size=(6, 6), mode="bicubic", antialias=True), True),
    "interp_nearest": ((IMG,), lambda t: F.interpolate(t, size=(28, 28), mode="nearest"), True),
    "interp_area": ((IMG,), lambda t: F.interpolate(t, size=(7, 7), mode="area"), True),
    "unfold": ((IMG,), lambda t: F.unfold(t, kernel_size=2, stride=2), True),
    "fold": ((IMG,), lambda t: F.fold(F.unfold(t, kernel_size=2, stride=2), (14, 14), kernel_size=2, stride=2), True),
    "pixel_shuffle": ((IMG,), lambda t: F.pixel_shuffle(t, 2), True),
    "grid_sample": ((IMG,), lambda t: F.grid_sample(t, torch.zeros(2, 5, 5, 2, device=t.device) + 0.3, align_corners=False), True),
    "adaptive_avg_pool2d": ((IMG,), lambda t: F.adaptive_avg_pool2d(t, 3), True),
    "max_pool2d": ((IMG,), lambda t: F.max_pool2d(t, 3, stride=2, padding=1), True),
    "avg_pool2d": ((IMG,), lambda t: F.avg_pool2d(t, 2), True),
    # --- statistics and special functions
    "std": ((X,), lambda x: x.std(dim=0), True),
    "var": ((X,), lambda x: x.var(dim=0), True),
    "cov": ((X,), lambda x: torch.cov(x), True),
    "corrcoef": ((X,), lambda x: torch.corrcoef(x), True),
    "histc": ((X,), lambda x: torch.histc(x, bins=8, min=-3, max=3), False),
    "erf": ((X,), lambda x: torch.erf(x), True),
    "erfinv": ((P,), lambda p: torch.erfinv(p * 1.8 - 0.9), True),
    "lgamma": ((P,), lambda p: torch.lgamma(p + 0.5), True),
    "digamma": ((P,), lambda p: torch.digamma(p + 0.5), True),
    "atan2": ((X, P), lambda x, p: torch.atan2(x, p + 0.1), True),
    "fft_rfft": ((X,), lambda x: torch.fft.rfft(x, dim=-1).abs(), True),
    "complex_exp": ((X,), lambda x: torch.view_as_real(torch.exp(1j * x)), True),
    "sinkhorn_step": ((A,), lambda a: (lambda q: q / q.sum(dim=0, keepdim=True) / 8)(torch.exp(a / 0.5)), True),
}


def run(name, dev, compiled):
    inputs, fn, diff = OPS[name]
    xs = [t.clone().to(dev) for t in inputs]
    if diff:
        xs[0].requires_grad_(True)
    f = torch.compile(fn, backend="neuron", dynamic=False) if compiled else fn
    out = f(*xs)
    grad = None
    if diff:
        out.float().sum().backward()
        grad = xs[0].grad.detach().float().cpu()
    return out.detach().float().cpu(), grad


def short(e):
    msg = " ".join(str(e).split())
    hit = re.search(r"failed to legalize operation '[^']+'|NCC_[A-Z]+\d+[^.]{0,120}|Invalid dtype[^.]{0,60}|No outputs found[^.]{0,40}|not implemented[^.]{0,80}", msg)
    return f"{type(e).__name__}: {hit.group(0) if hit else msg[:160]}"


def compare(ref, got):
    (o1, g1), (o2, g2) = ref, got
    if o1.shape != o2.shape:
        return f"WRONG shape {tuple(o2.shape)} vs {tuple(o1.shape)}"
    d = float((o1 - o2).abs().max()) if o1.numel() else 0.0
    scale = max(1.0, float(o1.abs().max())) if o1.numel() else 1.0
    if not d <= 1e-3 * scale:
        return f"WRONG output (max abs diff {d:.2e})"
    if g1 is not None:
        dg = float((g1 - g2).abs().max())
        sg = max(1.0, float(g1.abs().max()))
        if not dg <= 1e-3 * sg:
            return f"WRONG gradient (max abs diff {dg:.2e})"
    return "ok"


if __name__ == "__main__":
    names = list(OPS)
    args = sys.argv[1:]
    if args and re.fullmatch(r"\d+/\d+", args[0]):
        i, n = map(int, args[0].split("/"))
        names = names[i::n]
    elif args:
        names = args
    print(versions(), flush=True)
    rows = []
    for name in names:
        row = {"op": name}
        try:
            ref = run(name, "cpu", False)
        except Exception as e:  # noqa: BLE001
            row["cpu"] = short(e)
            print("OP", json.dumps(row), flush=True)
            rows.append(row)
            continue
        for tag, compiled in (("eager", False), ("compiled", True)):
            try:
                row[tag] = compare(ref, run(name, "neuron", compiled))
            except Exception as e:  # noqa: BLE001
                row[tag] = short(e)
                print(f"FULL {name} {tag}: " + " ".join(str(e).split())[:1500], flush=True)
        print("OP", json.dumps(row), flush=True)
        rows.append(row)
    w = max(len(r["op"]) for r in rows)
    print(f"\n{'operator':{w}s}  eager | compiled")
    for r in rows:
        print(f"{r['op']:{w}s}  {r.get('eager', r.get('cpu'))} | {r.get('compiled', '')}")
