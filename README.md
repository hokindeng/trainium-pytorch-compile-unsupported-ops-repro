# torch.compile: gradients of diagonal / pdist / cdist / det / rfft do not lower; nor do eigh, antialiased bicubic, randperm

**Area:** torch.compile · operators not lowered · **Status:** reproduces on torch-neuronx 2.14.3.1 with neuronx-cc 2.29 (December 2026) · **Run time:** a few minutes per case

We ran 135 small functions on CPU, in eager mode on the device and under `torch.compile(backend="neuron", dynamic=False)`, one process each, most of them forward and backward. Eager mode matches CPU for all 135. Compiled, 95 match, 5 are wrong (the `quantile` cases, [aws-neuron/torch-neuronx#1071](https://github.com/aws-neuron/torch-neuronx/issues/1071)) and 35 fail ([table](https://github.com/hokindeng/trainium-pytorch-compile-unsupported-ops-repro/blob/main/results/operators.md)):

| operators | forward only | with backward | message |
|---|---|---|---|
| `torch.diag`; `torch.diagonal` of a computed tensor, e.g. `torch.diagonal(x @ x.T)`; `torch.einsum("ii->i", x @ x.T)` | compiles | fails | `failed to legalize operation 'torch.operator' that was explicitly marked illegal` |
| `torch.pdist`, `torch.cdist` | compiles | fails | same |
| `linalg.det`, `slogdet`, `logdet` | compiles | fails | same |
| `torch.fft.rfft` | compiles | fails | `Complex decomposition failed for the torch.compile path` |
| `linalg.eigh`, `eigvalsh`, `svd`, `svdvals`, nuclear norm | fails | fails | `failed to legalize operation 'torch.operator' …` |
| `F.interpolate(mode="bicubic", antialias=True)` | fails | fails | same (bicubic without antialias and bilinear with it compile) |
| `torch.randperm` inside the compiled function | fails | fails | `failed to legalize operation 'torch.constant.bool'` |
| `linalg.qr`, `cholesky`, `inv`, `solve` | fails | fails | see [aws-neuron/aws-neuron-sdk#1438](https://github.com/aws-neuron/aws-neuron-sdk/issues/1438), which already covers these |

`torch.diagonal(a)` of a graph input compiles with its gradient; the diagonal of an intermediate result does not. `((x @ x.T) * torch.eye(n)).sum(-1)` is a form that compiles.

Two things made these slow to find in a large model. For most of them the forward pass compiles and only the backward fails, and the message does not name the operator (`torch.operator`), only a source line.

In stable-pretraining these stop Barlow Twins, VIbCReg, SimCo and All4One (gradient through the diagonal of a correlation matrix), W-MSE and DirectPred (`eigh`), MMCR (`svdvals`), AlignUniform (`pdist`), DenseCL and PIRL (`randperm`), and the multi-crop methods SwAV, LeJEPA and VISReg (timm's ViT resizes its position embedding for the small crops with antialiased bicubic interpolation) from compiling. All of them run in eager mode.

## Expected

These operators lower with their gradients, or, where an operator is out of scope, the error names the operator that could not be lowered.

## Why it matters

For most of these the forward pass compiles, so the failure appears only once a loss is differentiated, and the message does not name the operator. Thirteen of the 72 methods in the library cannot be compiled for these reasons.

## Run

Needs a Trainium instance with the Neuron PyTorch packages (we used the DLAMI environment `aws_neuronx_venv_torch_neuronx_2_14_3_1`); uses one NeuronCore. No dataset and no library other than `torch` and `torch-neuronx`.

```bash
python run.py diagonal
python run.py diag
python run.py einsum
python run.py pdist
python run.py cdist
python run.py det
python run.py rfft
python run.py eigh
python run.py randperm
python run.py eye_mask
python bicubic_antialias.py
```

Every run ends with a `RESULT:` line. To pick a core: `NEURON_RT_VISIBLE_CORES=3 python run.py`.

Files: `run.py` (ten cases, one per process); `bicubic_antialias.py` (`F.interpolate` in four mode / antialias combinations); `op_probe.py` (the 135-case probe that produced `results/operators.md`); [`results/operators.md`](results/operators.md) (the table referred to above).

## Output on trn2

```
$ python run.py diagonal
case: diagonal
  forward only        eager     matches CPU
  forward only        compiled  matches CPU
  forward + backward  eager     matches CPU
  forward + backward  compiled  RuntimeError: failed to legalize operation 'torch.operator'
RESULT: BUG REPRODUCED (does not compile)

$ python run.py diag
case: diag
  forward only        eager     matches CPU
  forward only        compiled  matches CPU
  forward + backward  eager     matches CPU
  forward + backward  compiled  RuntimeError: failed to legalize operation 'torch.operator'
RESULT: BUG REPRODUCED (does not compile)

$ python run.py einsum
case: einsum
  forward only        eager     matches CPU
  forward only        compiled  matches CPU
  forward + backward  eager     matches CPU
  forward + backward  compiled  RuntimeError: failed to legalize operation 'torch.operator'
RESULT: BUG REPRODUCED (does not compile)

$ python run.py pdist
case: pdist
  forward only        eager     matches CPU
  forward only        compiled  matches CPU
  forward + backward  eager     matches CPU
  forward + backward  compiled  RuntimeError: failed to legalize operation 'torch.operator'
RESULT: BUG REPRODUCED (does not compile)

$ python run.py cdist
case: cdist
  forward only        eager     matches CPU
  forward only        compiled  matches CPU
  forward + backward  eager     matches CPU
  forward + backward  compiled  RuntimeError: failed to legalize operation 'torch.operator'
RESULT: BUG REPRODUCED (does not compile)

$ python run.py det
case: det
  forward only        eager     matches CPU
  forward only        compiled  matches CPU
  forward + backward  eager     matches CPU
  forward + backward  compiled  RuntimeError: failed to legalize operation 'torch.operator'
RESULT: BUG REPRODUCED (does not compile)

$ python run.py rfft
case: rfft
  forward only        eager     matches CPU
  forward only        compiled  matches CPU
  forward + backward  eager     matches CPU
  forward + backward  compiled  RuntimeError: Complex decomposition failed for the torch.compile path: TypeError: Multiple dispatch fa
RESULT: BUG REPRODUCED (does not compile)

$ python run.py eigh
case: eigh
  forward only        eager     matches CPU
  forward only        compiled  BackendCompilerFailed: failed to legalize operation 'torch.operator'
RESULT: BUG REPRODUCED (does not compile)

$ python run.py randperm
case: randperm
  forward only        eager     matches CPU (runs; random)
  forward only        compiled  BackendCompilerFailed: failed to legalize operation 'torch.constant.bool'
RESULT: BUG REPRODUCED (does not compile)

$ python run.py eye_mask
case: eye_mask
  forward only        eager     matches CPU
  forward only        compiled  matches CPU
  forward + backward  eager     matches CPU
  forward + backward  compiled  matches CPU
RESULT: compiles
```

```
$ python bicubic_antialias.py
torch 2.14.0+cpu, torch-neuronx 2.14.3.1.5+b3b0a82, neuronx-cc 2.29.40821.0+49bd17bc, Python 3.12.3
bicubic  antialias=True: BackendCompilerFailed: backend='neuron' raised: RuntimeError: Neuron backend NEFF execution setup failed with unexpected error: Failed Torch-MLIR Neuron partial lowering from TorchFX IR -> StableHLO IR: loc("bicubic_antialias.py":15:0): error: failed to legalize operation 'torch.operator' that was explicitly ma
bicubic  antialias=False: compiles, max |compiled - eager| = 0.00e+00
bilinear antialias=True: compiles, max |compiled - eager| = 0.00e+00
bilinear antialias=False: compiles, max |compiled - eager| = 0.00e+00
nearest  antialias=False: compiles, max |compiled - eager| = 0.00e+00
RESULT: BUG REPRODUCED (fails for [('bicubic', True)])
```

Same text as a file: [`results/trn2_output.txt`](results/trn2_output.txt).

## Environment

```
torch-neuronx             : 2.14.3.1.5+b3b0a82
torch                     : 2.14.0+cpu
neuronx-cc                : 2.29.40821.0+49bd17bc
nki                       : 0.8.1+48175565016.gc1567cff
Neuron driver             : 2.32.27.0
aws-neuronx-runtime-lib   : 2.36.47.0-16ab5d80c
aws-neuronx-collectives   : 2.36.15.0-8875d385c
aws-neuronx-tools         : 2.34.58.0-e55ceef94
instance type             : trn2.48xlarge
logical NeuronCore config : 2
device usable from torch  : yes
OS                        : Linux-7.0.0-1021-aws-x86_64-with-glibc2.39
Python                    : 3.12.3
```

(`python -m torch_neuronx.collect_env`, Neuron DLAMI venv `aws_neuronx_venv_torch_neuronx_2_14_3_1`.)

## Context

Found while adding Trainium support (native PyTorch backend) to [stable-pretraining](https://github.com/galilai-group/stable-pretraining), a self-supervised learning library, by comparing every method with CPU on identical weights, inputs and random draws. Reported to the AWS Neuron team as [aws-neuron/torch-neuronx#1077](https://github.com/aws-neuron/torch-neuronx/issues/1077).

Author: Hokin Deng · License: Apache-2.0
