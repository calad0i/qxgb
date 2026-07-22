# qxgb

QXGBoost: quantized XGBoost Classifier for FPGA Deployment.

`qxgb` provides `QXGBClassifier` inheriting from `xgboost.XGBClassifier` with quantization aware training and registers the Alkaid tracer plugin for converting trained `(Q)XGBoost` boosters into RTL designs with [`Alkaid`](https://github.com/calad0i/alkaid).

## Installation

```bash
pip install qxgb
```

## Quick Start

```python
from qxgb import QXGBClassifier

# scale, bias: quantization hyper parameters
model = QXGBClassifier(scale=4, bias=2, n_estimators=32, max_depth=3, num_class=num_class)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

hw_bst = model.ibooster() # Integer booster

from alkaid.converter import trace_model
from alkaid.trace import FVArray, trace

inp = FVArray.new(16).quantize(0, 8, 0).as_new()
# Define input data format, and trace the model
# Extra argument allowed in `trace_model`:
# `leaf_quantizer`: leaf_vector -> (q_leaf_vector, bias) or None.
# It is not needed for quantized booster in general, but can be used for taw xgboost model when needed.
# `mode`: 'mux' or 'masking', whether to parse the tree as branch-mux or masked-addition.
# The former is more efficient in most cases, but 'masking' is kept just-in-case.
_, out = trace_model(hw_bst, inputs=inp, mode='mux')
comb = trace(inp, out)

hw_pred = comb.predict(X_test) # == y_pred
```

## Examples

Notebook examples are in [`examples/`](examples/):

- `jsc.ipynb`
- `mnist.ipynb`
- `nid.ipynb`

## License

LGPLv3. See [`LICENSE`](LICENSE).
