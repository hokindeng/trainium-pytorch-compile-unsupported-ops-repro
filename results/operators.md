# Operator probe

`op_probe.py`: 135 small functions, each run on CPU, on the `neuron` device in eager mode, and under `torch.compile(backend="neuron")`, forward and (where differentiable) backward. One process per operator.

- eager mode matches CPU for all 135 that ran
- compiled: 95 match CPU, 40 do not

## Compiled mode fails or is wrong

| operator | eager | compiled |
|---|---|---|
| `diag` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `barlow_on_diag` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `diagonal_of_product` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `diagonal_method_of_product` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `diagonal_batched_sum_reciprocal` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `pdist` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `cdist` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.eigh` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.eigvalsh` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.svd` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.svdvals` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.qr` | ok | not lowered: `failed to legalize operation 'torch.aten.linalg_qr'` |
| `linalg.cholesky` | ok | not lowered: `Higher-order operation 'with_effects' not implemented in the FxImporter` |
| `linalg.inv` | ok | not lowered: `Higher-order operation 'with_effects' not implemented in the FxImporter` |
| `linalg.solve` | ok | not lowered: `Higher-order operation 'with_effects' not implemented in the FxImporter` |
| `linalg.det` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.slogdet` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `logdet` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.matrix_norm_nuc` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.eigh_forward_only` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.svdvals_forward_only` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.cholesky_forward_only` | ok | not lowered: `Higher-order operation 'with_effects' not implemented in the FxImporter` |
| `linalg.inv_forward_only` | ok | not lowered: `Higher-order operation 'with_effects' not implemented in the FxImporter` |
| `linalg.eigvalsh_forward_only` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.svd_forward_only` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `linalg.qr_forward_only` | ok | not lowered: `failed to legalize operation 'torch.aten.linalg_qr'` |
| `linalg.solve_forward_only` | ok | not lowered: `Higher-order operation 'with_effects' not implemented in the FxImporter` |
| `linalg.matrix_norm_nuc_forward_only` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `diagonal_of_product_einsum` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `interp_bicubic_aa_forward_only` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `randperm_then_sort` | ok | not lowered: `failed to legalize operation 'torch.constant.bool'` |
| `randperm_then_sum` | ok | not lowered: `failed to legalize operation 'torch.constant.bool'` |
| `quantile` | ok | **WRONG output (max abs diff 3.19e-01)** |
| `quantile_forward_only` | ok | **WRONG output (max abs diff 3.19e-01)** |
| `quantile_median` | ok | **WRONG output (max abs diff 2.04e-01)** |
| `quantile_flat` | ok | **WRONG output (max abs diff 1.23e-03)** |
| `nanquantile` | ok | **WRONG output (max abs diff 3.19e-01)** |
| `interp_bicubic_aa` | ok | not lowered: `failed to legalize operation 'torch.operator'` |
| `fft_rfft` | ok | not lowered: `Complex decomposition failed for the torch.compile path` |
| `complex_exp` | ok | fails: `'NoneType' object is not callable` |

## Compiled mode matches CPU

`diagonal`, `diagonal_dims`, `diag_embed`, `trace`, `tril`, `triu_1`, `eye_mask`, `off_diagonal_view`, `fill_diagonal_`, `diag_forward_only`, `bool_mask_index_put`, `cosine_similarity`, `normalize`, `linalg.pinv`, `linalg.matrix_norm_fro`, `linalg.vector_norm`, `matrix_exp`, `linalg.det_forward_only`, `pdist_forward_only`, `cdist_forward_only`, `linalg.slogdet_forward_only`, `logdet_forward_only`, `diagonal_of_product_forward_only`, `diagonal_of_product_eye_mask`, `fft_rfft_forward_only`, `rand_shape`, `randn_like_zero_scale`, `bernoulli_shape`, `multinomial_shape`, `dropout_p0`, `einsum`, `kron`, `sort`, `argsort`, `topk`, `topk_indices`, `kthvalue`, `median`, `max_argmax`, `cumsum`, `cumprod`, `logcumsumexp`, `flip`, `roll`, `unique`, `nonzero`, `masked_select`, `bool_index`, `bincount`, `searchsorted`, `gather`, `scatter`, `scatter_add`, `scatter_reduce_amax`, `index_select`, `index_put`, `index_put_accumulate`, `index_assign_2d`, `advanced_index`, `masked_fill_inf`, `where`, `one_hot`, `logsumexp`, `log_softmax`, `cross_entropy`, `cross_entropy_smooth`, `cross_entropy_soft`, `nll_loss`, `kl_div`, `bce_with_logits`, `smooth_l1`, `infonce_8x8`, `interp_bilinear`, `interp_bilinear_aa`, `interp_bicubic`, `interp_nearest`, `interp_area`, `unfold`, `fold`, `pixel_shuffle`, `grid_sample`, `adaptive_avg_pool2d`, `max_pool2d`, `avg_pool2d`, `std`, `var`, `cov`, `corrcoef`, `histc`, `erf`, `erfinv`, `lgamma`, `digamma`, `atan2`, `sinkhorn_step`
