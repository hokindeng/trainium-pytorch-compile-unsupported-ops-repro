"""torch.compile(backend="neuron"): operators that compile in the forward pass but not with their gradient,
and operators that do not compile at all. One case per process (a failed compilation can resurface on a
later call in the same process).

    python run.py [CASE=diagonal]

    diagonal  torch.diagonal(x @ x.T)                  forward compiles, backward fails
    diag      torch.diag(x @ x.T)                      forward compiles, backward fails
    einsum    torch.einsum("ii->i", x @ x.T)           forward compiles, backward fails
    pdist     torch.pdist(x)                           forward compiles, backward fails
    cdist     torch.cdist(x, x[:4])                    forward compiles, backward fails
    det       torch.linalg.det(a)                      forward compiles, backward fails
    rfft      torch.fft.rfft(x).abs()                  forward compiles, backward fails
    eigh      torch.linalg.eigh(a).eigenvalues         fails
    randperm  x[torch.randperm(8)].sum(0)              fails
    eye_mask  ((x @ x.T) * torch.eye(8)).sum(-1)       compiles with its gradient (a form of `diagonal` that works)
"""
import re
import sys

import torch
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

CASES = {
    "diagonal": lambda x, a: torch.diagonal(x @ x.T),
    "diag": lambda x, a: torch.diag(x @ x.T),
    "einsum": lambda x, a: torch.einsum("ii->i", x @ x.T),
    "pdist": lambda x, a: torch.pdist(x, p=2),
    "cdist": lambda x, a: torch.cdist(x, x[:4]),
    "det": lambda x, a: torch.linalg.det(a),
    "rfft": lambda x, a: torch.fft.rfft(x, dim=-1).abs(),
    "eigh": lambda x, a: torch.linalg.eigh(a).eigenvalues,
    "randperm": lambda x, a: x[torch.randperm(8, device=x.device)].sum(0),
    "eye_mask": lambda x, a: ((x @ x.T) * torch.eye(8, device=x.device)).sum(-1),
}
case = sys.argv[1] if len(sys.argv) > 1 else "diagonal"
fn = CASES[case]
g = torch.Generator().manual_seed(0)
X = torch.randn(8, 16, generator=g)
A = X @ X.T / 16 + torch.eye(8)  # symmetric positive definite


def run(device, compiled, backward):
    x, a = X.clone().to(device).requires_grad_(backward), A.clone().to(device).requires_grad_(backward)
    f = torch.compile(fn, backend="neuron", dynamic=False) if compiled else fn
    out = f(x, a)
    if not backward:
        return out.detach().cpu(), None
    out.float().pow(2).sum().backward()
    return out.detach().cpu(), torch.cat([t.grad.cpu().flatten() for t in (x, a) if t.grad is not None])


def describe(e):
    msg = " ".join(str(e).split())
    hit = re.search(r"(failed to legalize operation '[^']+'|Higher-order operation '[^']+' not implemented[^\"]{0,60}|Complex decomposition failed[^\"]{0,60}|NCC_[A-Z]+\d+[^\"]{0,120})", msg)
    return f"{type(e).__name__}: {hit.group(0) if hit else msg[:200]}"


print(versions())
print(f"case: {case}")
failed = False
for backward in (False, True):
    label = "forward + backward" if backward else "forward only      "
    ref_out, ref_grad = run("cpu", False, backward)
    for tag, compiled in (("eager", False), ("compiled", True)):
        try:
            out, grad = run("neuron", compiled, backward)
            same = case == "randperm" or (
                torch.allclose(out.float(), ref_out.float(), atol=1e-4, rtol=1e-4)
                and (grad is None or torch.allclose(grad, ref_grad, atol=1e-4, rtol=1e-4))
            )
            print(f"  {label}  {tag:8s}  {'matches CPU' if same else 'DIFFERS from CPU'}" + (" (runs; random)" if case == "randperm" else ""))
        except Exception as e:  # noqa: BLE001
            failed = failed or compiled
            print(f"  {label}  {tag:8s}  {describe(e)}")
            if compiled:
                break
    if failed:
        break
print("RESULT:", "BUG REPRODUCED (does not compile)" if failed else "compiles")
