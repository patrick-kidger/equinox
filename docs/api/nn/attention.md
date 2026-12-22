# Attention

::: equinox.nn.MultiheadAttention
    options:
        members:
            - __init__
            - __call__

### Matching PyTorch's packed QKV initialisation

For self-attention with equal input and output widths, [PyTorch's
`MultiheadAttention`](https://github.com/pytorch/pytorch/blob/main/torch/nn/modules/activation.py)
initialises one stacked query, key and value matrix with Xavier uniform.
The shape matters. A matrix of shape `(3 * width, width)` has a larger fan-out
than three separately initialised square matrices, so its entries have a smaller
variance than separate Xavier draws.

Equinox uses the usual `Linear` initialisation for each projection. To match
PyTorch's distribution, split a single Xavier draw across the three input
projections and zero all four biases. The output projection keeps its
original weight.

```python
import equinox as eqx
import jax
import jax.numpy as jnp

width = 64
key, init_key = jax.random.split(jax.random.PRNGKey(0))
attn = eqx.nn.MultiheadAttention(
    num_heads=4,
    query_size=width,
    use_query_bias=True,
    use_key_bias=True,
    use_value_bias=True,
    use_output_bias=True,
    key=key,
)
qkv = jax.nn.initializers.glorot_uniform()(init_key, (3 * width, width))
attn = eqx.tree_at(
    lambda m: (m.query_proj.weight, m.key_proj.weight, m.value_proj.weight),
    attn,
    tuple(jnp.split(qkv, 3)),
)
attn = eqx.tree_at(
    lambda m: (m.query_proj.bias, m.key_proj.bias, m.value_proj.bias, m.output_proj.bias),
    attn,
    replace_fn=jnp.zeros_like,
)
```

---

::: equinox.nn.RotaryPositionalEmbedding
    options:
        members:
            - __init__
            - __call__
