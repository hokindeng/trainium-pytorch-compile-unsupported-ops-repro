"""torch.compile(backend="neuron") cannot lower antialiased bicubic interpolation."""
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

print(versions())
x = torch.randn(1, 384, 14, 14, device="neuron")
failed = []
for mode, antialias in (("bicubic", True), ("bicubic", False), ("bilinear", True), ("bilinear", False), ("nearest", False)):
    kw = {} if mode == "nearest" else {"antialias": antialias}

    def f(t, mode=mode, kw=kw):
        return F.interpolate(t, size=(6, 6), mode=mode, **kw)

    eager = f(x).cpu()
    try:
        out = torch.compile(f, backend="neuron", dynamic=False)(x).cpu()
        print(f"{mode:8s} antialias={antialias}: compiles, max |compiled - eager| = {float((out - eager).abs().max()):.2e}")
    except Exception as e:  # noqa: BLE001
        failed.append((mode, antialias))
        msg = " ".join(str(e).split())
        print(f"{mode:8s} antialias={antialias}: {type(e).__name__}: {msg[:300]}")
print("RESULT:", f"BUG REPRODUCED (fails for {failed})" if failed else "all modes compile")
