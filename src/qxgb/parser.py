import json
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import xgboost as xgb
from alkaid._binary import get_lsb_loc
from alkaid.converter.plugin import ALIRTracerPluginBase
from alkaid.trace import FVariable, FVArray, HWConfig
from alkaid.trace.ops import reduce
from alkaid.typing import solver_options_t
from numpy.typing import NDArray
from xgboost import Booster


class XGBTree(NamedTuple):
    values: NDArray[np.floating]
    lt_to: NDArray[np.integer]
    ge_to: NDArray[np.integer]
    split_idx: NDArray[np.integer]
    bias: float


def json_to_tree(tree_json: dict, quantizer: Callable[[np.ndarray], tuple[np.ndarray, float]] | None = None):
    values = np.array(tree_json['split_conditions'])
    lt_to = np.array(tree_json['left_children'])
    ge_to = np.array(tree_json['right_children'])
    split_idx = np.array(tree_json['split_indices'])

    if quantizer is not None:
        mask = lt_to == -1
        values[mask], bias = quantizer(np.array(values[mask]))
    else:
        bias = 0.0

    return XGBTree(values, lt_to, ge_to, split_idx, bias)


def _parse_tree(idx: int, inp: list[float] | FVArray, tree: XGBTree):
    lt_idx, ge_idx = tree.lt_to[idx], tree.ge_to[idx]
    if lt_idx == -1:
        assert ge_idx == -1
        return tree.values[idx]  # cond is weight for leaf

    lt_val = _parse_tree(lt_idx, inp, tree)
    ge_val = _parse_tree(ge_idx, inp, tree)

    cond = inp[tree.split_idx[idx]] < tree.values[idx]
    if isinstance(cond, FVariable):
        return cond.msb_mux(lt_val, ge_val)
    return lt_val if cond else ge_val


def _parse_tree_masking(idx: int, inp: list[float] | FVArray, tree: XGBTree, mask: bool | FVariable):
    lt_idx, ge_idx = tree.lt_to[idx], tree.ge_to[idx]
    if lt_idx == -1:
        assert ge_idx == -1
        v = tree.values[idx]
        return [(-mask * 2.0 ** get_lsb_loc(v)) & v]

    cond = inp[tree.split_idx[idx]] < tree.values[idx]
    lt_val = _parse_tree_masking(lt_idx, inp, tree, mask & cond)
    ge_val = _parse_tree_masking(ge_idx, inp, tree, mask & ~cond)

    return lt_val + ge_val


def _merge(a, b):
    if not isinstance(a, FVariable) and not isinstance(b, FVariable):
        return a + b
    return a | b


def parse_tree(inp: list[float] | FVArray, tree: XGBTree, mode: str):
    if mode == 'mux':
        return _parse_tree(0, inp, tree)
    elif mode == 'masking':
        _list = _parse_tree_masking(0, inp, tree, True)
        return reduce(_merge, np.array(_list))


def _parse_xgb_bdt(
    booster: xgb.core.Booster,
    inp: FVArray | list[float],
    mode: str = 'mux',
    leaf_q: Callable[[np.ndarray], tuple[np.ndarray, float]] | None = None,
):
    bdt_json = json.loads(booster.save_raw('json'))

    model_param = bdt_json['learner']['learner_model_param']
    booster_ = bdt_json['learner']['gradient_booster']
    num_class = int(model_param['num_class'])
    num_feature = int(model_param['num_feature'])
    assert len(inp) == num_feature, f'{len(inp)=} != {num_feature=}'
    base_score = (
        json.loads(model_param['base_score']) if isinstance(model_param['base_score'], str) else model_param['base_score']
    )
    base_score = np.array(base_score)

    trees = [json_to_tree(t, leaf_q) for t in bdt_json['learner']['gradient_booster']['model']['trees']]
    # tree_vals = [parse_tree(inp, t, mode) for t in trees]
    tree_info = booster_['model']['tree_info']

    if leaf_q is not None:
        base_score, _ = leaf_q(base_score)

    _ret = {}
    for idx, tree in zip(tree_info, trees):
        val = parse_tree(inp, tree, mode)
        _ret.setdefault(idx, []).append(val)
        base_score[idx] -= tree.bias

    ret: dict[int, FVArray | np.ndarray]
    if isinstance(inp, FVArray):
        ret = {idx: FVArray(np.array(vals), inp.solver_options, inp.hwconf) for idx, vals in _ret.items()}
    else:
        ret = {idx: np.array(vals) for idx, vals in _ret.items()}

    assert len(ret) == num_class
    return ret, base_score


def extract_leaf_indices(
    booster: xgb.Booster,
    X: NDArray,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Extract leaf indices and metadata from a trained booster.

    Returns:
        leaf_indices: (n_samples, n_trees) int32 — absolute index into flattened leaf table
        leaf_offsets: (n_trees+1,) int32 — cumulative number of leaves per tree
        tree_info: (n_trees,) int32 — class index for each tree
        leaf_values: (total_leaves,) float64 — initial leaf values
    """
    bdt_json = json.loads(booster.save_raw('json'))
    trees_json = bdt_json['learner']['gradient_booster']['model']['trees']
    tree_info = np.array(bdt_json['learner']['gradient_booster']['model']['tree_info'], dtype=np.int32)
    n_trees = len(trees_json)

    # Build per-tree leaf info: node_id → local leaf index, and collect leaf values
    leaf_offsets = [0]
    leaf_values_list = []
    node_to_leaf = []  # per tree: dict mapping node_id → local leaf index

    for tree_json in trees_json:
        left_children = tree_json['left_children']
        split_conds = tree_json['split_conditions']
        mapping = {}
        local_idx = 0
        for node_id in range(len(left_children)):
            if left_children[node_id] == -1:
                mapping[node_id] = local_idx
                leaf_values_list.append(split_conds[node_id])
                local_idx += 1
        node_to_leaf.append(mapping)
        leaf_offsets.append(leaf_offsets[-1] + local_idx)

    leaf_offsets = np.array(leaf_offsets, dtype=np.int32)
    leaf_values = np.array(leaf_values_list, dtype=np.float64)

    # Get per-sample leaf node IDs from XGBoost
    dmat = xgb.DMatrix(X)
    raw_leaf_ids = booster.predict(dmat, pred_leaf=True)  # (n_samples, n_trees)
    if raw_leaf_ids.ndim == 1:
        raw_leaf_ids = raw_leaf_ids[:, np.newaxis]

    # Map node IDs to absolute indices in flattened leaf table
    leaf_indices = np.empty_like(raw_leaf_ids, dtype=np.int32)
    for t in range(n_trees):
        offset = leaf_offsets[t]
        mapping = node_to_leaf[t]
        for i in range(len(X)):
            node_id = int(raw_leaf_ids[i, t])
            leaf_indices[i, t] = offset + mapping[node_id]

    return leaf_indices, leaf_offsets, tree_info, leaf_values


class QXGBParser(ALIRTracerPluginBase):
    model: Booster

    def __init__(
        self,
        model: Booster,
        hwconf: HWConfig,
        solver_options: solver_options_t | None = None,
        leaf_quantizer: Callable[[np.ndarray], tuple[np.ndarray, float]] | None = None,
        mode: str = 'mux',
    ):
        super().__init__(model, hwconf, solver_options)  # type: ignore
        self.mode = mode
        self.leaf_q = leaf_quantizer

    def get_input_shapes(self) -> tuple[tuple[int, ...]]:
        shape = self.model.num_features()
        return ((shape,),)

    def apply_model(self, verbose: bool, inputs: tuple[FVArray, ...]) -> tuple[dict[str, FVArray], list[str]]:
        assert len(inputs) == 1
        _ret, base_score = _parse_xgb_bdt(self.model, inputs[0], self.mode, self.leaf_q)
        val = np.concatenate([np.sum(vals, keepdims=True) for idx, vals in _ret.items()])
        ret = {f'class_{idx}': vals for idx, vals in _ret.items()}
        ret['raw_output'] = val
        # base_score, _ = self.leaf_q(base_score) if self.leaf_q is not None else (base_score, 0.0)

        if isinstance(inputs[0], FVArray):
            base_score = FVArray(base_score.astype(object), inputs[0].solver_options, inputs[0].hwconf)
        ret['base_score'] = base_score
        ret['output'] = ret['raw_output'] + base_score
        return ret, ['output']  # type: ignore
