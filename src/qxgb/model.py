import copy
import json
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb
from numpy.typing import ArrayLike, NDArray
from xgboost import Booster, DMatrix, XGBClassifier, XGBModel
from xgboost._typing import EvalsLog
from xgboost.callback import CallbackContainer, EarlyStopping, EvaluationMonitor, TrainingCallback
from xgboost.compat import _is_cudf_df, _is_cudf_ser, _is_cupy_alike, _is_polars_lazyframe, import_cupy
from xgboost.config import config_context
from xgboost.core import Metric, PlainObj, _RefMixIn
from xgboost.sklearn import _objective_decorator, _wrap_evaluation_matrices, get_model_categories
from xgboost.training import _RefError


def quantize_latest_leaf(quantizer: Callable[[NDArray], NDArray], bst: Booster):  # type: ignore
    bst_j = json.loads(bst.save_raw('json'))
    n_classes = int(bst_j['learner']['learner_model_param']['num_class'])
    base_score = json.loads(bst_j['learner']['learner_model_param']['base_score'])
    model_j = bst_j['learner']['gradient_booster']['model']
    for i, tree in zip(model_j['tree_info'][-n_classes:], model_j['trees'][-n_classes:]):
        left_child = np.array(tree['left_children'])
        conds = np.array(tree['split_conditions'])
        leaf_values = conds[left_child == -1]
        qleaf_vals = quantizer(leaf_values)
        bias = np.min(qleaf_vals)
        qleaf_vals -= bias
        conds[left_child == -1] = qleaf_vals
        base_score[i] += bias
        tree['split_conditions'] = conds.tolist()
    bst_j['learner']['learner_model_param']['base_score'] = json.dumps(base_score)
    new_bst = xgb.Booster()
    new_bst.load_model(bytearray(json.dumps(bst_j), 'utf-8'))
    return new_bst


class QXGBClassifier(XGBClassifier):
    def __init__(
        self, scale: float | Callable[[Booster], float], bias: float | Callable[[NDArray], float], quantizer=None, **kwargs
    ):
        super().__init__(**kwargs)

        self.scale = scale
        self.bias = bias
        self._quantizer = quantizer

    def _wrapper_params(self):
        params = super()._wrapper_params()
        params.add('scale')
        params.add('bias')
        return params

    def quantizer(self, leaf_values: NDArray) -> NDArray:
        if self._quantizer is not None:
            return self._quantizer(leaf_values)
        _scale = self.scale if isinstance(self.scale, (int, float)) else self.scale(self._Booster)
        _bias = self.bias if isinstance(self.bias, (int, float)) else self.bias(leaf_values)
        return np.maximum(np.round((leaf_values - _bias) * _scale), 0) / _scale + _bias

    @staticmethod
    def quantize_latest_leaf(quantizer: Callable[[NDArray], NDArray], bst: Booster):  # type: ignore
        bst_j = json.loads(bst.save_raw('json'))
        n_classes = int(bst_j['learner']['learner_model_param']['num_class'])
        base_score = json.loads(bst_j['learner']['learner_model_param']['base_score'])
        model_j = bst_j['learner']['gradient_booster']['model']
        for i, tree in zip(model_j['tree_info'][-n_classes:], model_j['trees'][-n_classes:]):
            left_child = np.array(tree['left_children'])
            conds = np.array(tree['split_conditions'])
            leaf_values = conds[left_child == -1]
            qleaf_vals = quantizer(leaf_values)
            bias = np.min(qleaf_vals)
            qleaf_vals -= bias
            conds[left_child == -1] = qleaf_vals
            base_score[i] += bias
            tree['split_conditions'] = conds.tolist()
        bst_j['learner']['learner_model_param']['base_score'] = json.dumps(base_score)
        new_bst = xgb.Booster()
        new_bst.load_model(bytearray(json.dumps(bst_j), 'utf-8'))
        return new_bst

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
        base_margin: ArrayLike | None = None,
        eval_set: Sequence[tuple[ArrayLike, ArrayLike]] | None = None,
        verbose: bool | int = True,
        xgb_model: Booster | str | XGBModel | None = None,
        sample_weight_eval_set: Sequence[ArrayLike] | None = None,
        base_margin_eval_set: Sequence[ArrayLike] | None = None,
        feature_weights: ArrayLike | None = None,
    ) -> 'XGBClassifier':
        # pylint: disable = attribute-defined-outside-init,too-many-statements
        with config_context(verbosity=self.verbosity):
            # We keep the n_classes_ as a simple member instead of loading it from
            # booster in a Python property. This way we can have efficient and
            # thread-safe prediction.
            if _is_polars_lazyframe(y):
                y = y.collect()  # type: ignore
            if _is_cudf_df(y) or _is_cudf_ser(y):
                cp = import_cupy()

                classes = cp.unique(y.values)  # type: ignore
                self.n_classes_ = len(classes)
                expected_classes = cp.array(self.classes_)
            elif _is_cupy_alike(y):
                cp = import_cupy()

                classes = cp.unique(y)
                self.n_classes_ = len(classes)
                expected_classes = cp.array(self.classes_)
            else:
                classes = np.unique(np.asarray(y))
                self.n_classes_ = len(classes)
                expected_classes = self.classes_
            if classes.shape != expected_classes.shape or not (classes == expected_classes).all():
                raise ValueError(
                    f'Invalid classes inferred from unique values of `y`.  Expected: {expected_classes}, got {classes}'
                )

            params = self.get_xgb_params()

            if callable(self.objective):
                obj: PlainObj | None = _objective_decorator(self.objective)  # type: ignore
                # Use default value. Is it really not used ?
                params['objective'] = 'binary:logistic'
            else:
                obj = None

            if self.n_classes_ > 2:
                # Switch to using a multiclass objective in the underlying XGB instance
                if params.get('objective', None) != 'multi:softmax':
                    params['objective'] = 'multi:softprob'
                params['num_class'] = self.n_classes_

            model, metric, params, feature_weights = self._configure_fit(xgb_model, params, feature_weights)
            model, feature_types = get_model_categories(X, model, self.feature_types)  # type: ignore

            evals_result: EvalsLog = {}
            train_dmatrix, evals = _wrap_evaluation_matrices(
                missing=self.missing,
                X=X,
                y=y,
                group=None,
                qid=None,
                sample_weight=sample_weight,
                base_margin=base_margin,
                feature_weights=feature_weights,
                eval_set=eval_set,
                sample_weight_eval_set=sample_weight_eval_set,
                base_margin_eval_set=base_margin_eval_set,
                eval_group=None,
                eval_qid=None,
                create_dmatrix=self._create_dmatrix,
                enable_categorical=self.enable_categorical,
                feature_types=feature_types,
            )

            self._Booster = self._train(
                params,
                train_dmatrix,
                self.get_num_boosting_rounds(),
                evals=evals,
                early_stopping_rounds=self.early_stopping_rounds,
                evals_result=evals_result,
                obj=obj,
                custom_metric=metric,
                verbose_eval=verbose,
                xgb_model=model,
                callbacks=self.callbacks,
            )

            if not callable(self.objective):
                self.objective = params['objective']

            self._set_evaluation_result(evals_result)
            return self

    def _train(
        self,
        params: dict[str, Any],
        dtrain: DMatrix,
        num_boost_round: int = 10,
        *,
        evals: Sequence[tuple[DMatrix, str]] | None = None,
        obj: PlainObj | None = None,
        maximize: bool | None = None,
        early_stopping_rounds: int | None = None,
        evals_result: TrainingCallback.EvalsLog | None = None,
        verbose_eval: bool | int = True,
        xgb_model: str | Path | Booster | bytearray | None = None,
        callbacks: Sequence[TrainingCallback] | None = None,
        custom_metric: Metric | None = None,
        verbose: bool = False,
    ) -> Booster:
        callbacks = [] if callbacks is None else copy.copy(list(callbacks))
        evals = list(evals) if evals else []

        for va, _ in evals:
            if not isinstance(va, DMatrix):
                raise TypeError('Invalid type for the `evals`.')

            if isinstance(va, _RefMixIn) and va.ref is not weakref.ref(dtrain) and va is not dtrain:
                raise ValueError(_RefError)

        bst = Booster(params, [dtrain] + [d[0] for d in evals], model_file=xgb_model)
        start_iteration = 0

        if verbose_eval:
            verbose_eval = 1 if verbose_eval is True else verbose_eval
            callbacks.append(EvaluationMonitor(period=verbose_eval))
        if early_stopping_rounds:
            callbacks.append(EarlyStopping(rounds=early_stopping_rounds, maximize=maximize))
        cb_container = CallbackContainer(callbacks, metric=custom_metric, output_margin=callable(obj))

        bst = cb_container.before_training(bst)

        for i in range(start_iteration, num_boost_round):
            if cb_container.before_iteration(bst, i, dtrain, evals):
                break

            bst = xgb.train(params, dtrain, num_boost_round=1, xgb_model=bst, verbose_eval=False)

            bst = quantize_latest_leaf(self.quantizer, bst)

            if evals is not None:
                evals_result = {}
                bst.eval_set(evals, iteration=i)
                if evals_result is not None:
                    evals_result.update(cb_container.history)

            if cb_container.after_iteration(bst, i, dtrain, evals):
                break

        bst = cb_container.after_training(bst)

        if evals_result is not None:
            evals_result.update(cb_container.history)

        return bst.reset()

    def ibooster(self):
        _scale = self.scale if isinstance(self.scale, (int, float)) else self.scale(self._Booster)

        bst_j = json.loads(self._Booster.save_raw('json'))
        model_j = bst_j['learner']['gradient_booster']['model']
        for i, tree in zip(model_j['tree_info'], model_j['trees']):
            left_child = np.array(tree['left_children'])
            conds = np.array(tree['split_conditions'])
            leaf_values = conds[left_child == -1]
            leaf_vals = np.round(leaf_values * _scale)
            conds[left_child == -1] = leaf_vals
            tree['split_conditions'] = conds.tolist()

        base_score = np.array(json.loads(bst_j['learner']['learner_model_param']['base_score']))
        base_score = np.round(base_score * _scale)
        base_score = json.dumps(base_score.tolist())
        bst_j['learner']['learner_model_param']['base_score'] = base_score
        new_bst = xgb.Booster()
        new_bst.load_model(bytearray(json.dumps(bst_j), 'utf-8'))
        return new_bst
