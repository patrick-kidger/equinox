# Pooling

::: equinox.nn.Pool
    options:
        members:
            - __init__
            - __call__

---

::: equinox.nn.AvgPool1d
    options:
        members:
            - __init__
            - __call__

---

::: equinox.nn.AvgPool2d
    options:
        members:
            - __init__
            - __call__

---

::: equinox.nn.AvgPool3d
    options:
        members:
            - __init__
            - __call__

---

::: equinox.nn.MaxPool1d
    options:
        members:
            - __init__
            - __call__

---

::: equinox.nn.MaxPool2d
    options:
        members:
            - __init__
            - __call__

---

::: equinox.nn.MaxPool3d
    options:
        members:
            - __init__
            - __call__

---

!!! note "Adaptive pooling in Equinox and PyTorch"

    Equinox splits each spatial axis into non-overlapping windows, placing the longer
    windows first when the input length is not divisible by the output length. PyTorch's
    adaptive pooling windows can overlap in this case.

    For a channel containing `[0, 1, 2, 3, 4]`, `AdaptiveAvgPool1d(2)` returns
    `[1.0, 3.5]` in Equinox and `[1.0, 3.0]` in PyTorch. The second window contains
    `[3, 4]` in Equinox and `[2, 3, 4]` in PyTorch.

::: equinox.nn.AdaptivePool
    options:
        members:
            - __init__
            - __call__


---

::: equinox.nn.AdaptiveAvgPool1d
    options:
        members:
            - __init__
            - __call__


---

::: equinox.nn.AdaptiveAvgPool2d
    options:
        members:
            - __init__
            - __call__

---

::: equinox.nn.AdaptiveAvgPool3d
    options:
        members:
            - __init__
            - __call__


---

::: equinox.nn.AdaptiveMaxPool1d
    options:
        members:
            - __init__
            - __call__


---

::: equinox.nn.AdaptiveMaxPool2d
    options:
        members:
            - __init__
            - __call__

---

::: equinox.nn.AdaptiveMaxPool3d
    options:
        members:
            - __init__
            - __call__