import numpy as np
import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (
    accuracy_score,
    explained_variance_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterGrid

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None


DEFAULT_TARGET_TRANSFORM = "adaptive_tabsyn_log"
PAPER_TARGET_TRANSFORM = "tabsyn_log_clip"


def _random_seed(info):
    return int(os.environ.get("LCATS_MLE_RANDOM_SEED", info.get("mle_random_seed", 42)))


def get_mle_protocol(info, reference_values=None):
    """Return the explicit MLE protocol recorded alongside every result."""
    transform = os.environ.get(
        "LCATS_MLE_TARGET_TRANSFORM",
        info.get("mle_target_transform", DEFAULT_TARGET_TRANSFORM),
    )
    if isinstance(transform, str):
        transform = {"name": transform}

    name = transform.get("name", DEFAULT_TARGET_TRANSFORM)
    protocol = {
        "task_type": info["task_type"],
        "target_transform": name,
        "random_seed": _random_seed(info),
    }
    if name == PAPER_TARGET_TRANSFORM:
        protocol["clip_min"] = float(transform.get("clip_min", 1.0))
        protocol["clip_max"] = float(transform.get("clip_max", 20000.0))
    elif name == DEFAULT_TARGET_TRANSFORM:
        stats = info.get("_mle_reference_target_stats")
        if stats is None and reference_values is not None:
            reference_values = np.asarray(reference_values, dtype=np.float64)
            reference_values = reference_values[np.isfinite(reference_values)]
            if reference_values.size:
                stats = {
                    "min": float(reference_values.min()),
                    "max": float(reference_values.max()),
                    "std": float(reference_values.std()),
                    "source": "real_test_fallback",
                }
        if not stats:
            raise ValueError(
                "Adaptive regression MLE requires real target statistics. "
                "Run through eval/eval_mle.py or provide a real reference split."
            )

        ref_min = float(stats["min"])
        ref_max = float(stats["max"])
        ref_std = float(stats["std"])
        if not np.isfinite([ref_min, ref_max, ref_std]).all() or ref_std <= 0:
            raise ValueError("Regression target in the real reference split must have non-zero variance")

        protocol.update({
            "reference_min": ref_min,
            "reference_max": ref_max,
            "reference_std": ref_std,
            "reference_source": stats.get("source", "real_train"),
        })
        if ref_min >= 1.0:
            protocol["transform_family"] = "positive_log"
            protocol["clip_min"] = 1.0
            # Preserve the paper scale only when 20,000 is inside the real
            # target range. A dataset entirely above it (such as King) must
            # not be collapsed to a constant.
            protocol["clip_max"] = 20000.0 if ref_min < 20000.0 < ref_max else None
        elif ref_min >= 0.0:
            protocol["transform_family"] = "log1p"
        else:
            protocol["transform_family"] = "signed_log1p"
    return protocol


def _transform_regression_target(values, protocol):
    values = np.asarray(values, dtype=np.float64)
    name = protocol["target_transform"]

    if name == DEFAULT_TARGET_TRANSFORM:
        family = protocol["transform_family"]
        if family == "positive_log":
            values = np.maximum(values, protocol["clip_min"])
            if protocol.get("clip_max") is not None:
                values = np.minimum(values, protocol["clip_max"])
            return np.log(values)
        if family == "log1p":
            return np.log1p(np.maximum(values, 0.0))
        return np.sign(values) * np.log1p(np.abs(values))
    if name == PAPER_TARGET_TRANSFORM:
        # This is the protocol used by the original TabSyn MLE implementation
        # and by the paper table. Apply it identically to train/validation/test.
        return np.log(np.clip(values, protocol["clip_min"], protocol["clip_max"]))
    if name == "log1p":
        if np.nanmin(values) < 0:
            raise ValueError("mle_target_transform='log1p' requires non-negative targets")
        return np.log1p(values)
    if name == "none":
        return values
    raise ValueError(
        f"Unknown MLE target transform {name!r}; expected "
        f"{DEFAULT_TARGET_TRANSFORM!r}, {PAPER_TARGET_TRANSFORM!r}, 'log1p', or 'none'"
    )


def feat_transform(data, info, label_encoder=None, encoders=None, col_stats=None, y_stats=None):
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder

    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']

    num_cols = len(num_col_idx + cat_col_idx + target_col_idx)
    features = []

    if encoders is None:
        encoders = {}
    if col_stats is None:
        col_stats = {}
    if y_stats is None:
        y_stats = {}

    labels = None

    for idx in range(num_cols):
        col = data[:, idx]

        if idx in target_col_idx:
            if info['task_type'] != 'regression':
                if label_encoder is None:
                    label_encoder = LabelEncoder()
                    label_encoder.fit(col)
                labels = label_encoder.transform(col)
            else:
                # Keep the raw target here. A single explicit transform is
                # applied later to train/validation/test under one protocol.
                labels = col.astype(np.float64)

            continue

        if idx in num_col_idx:
            col = col.astype(np.float32)

            if idx not in col_stats:
                col_stats[idx] = {
                    'min': float(np.min(col)),
                    'max': float(np.max(col)),
                }

            col_min = col_stats[idx]['min']
            col_max = col_stats[idx]['max']

            if col_max == col_min:
                feature = np.zeros_like(col, dtype=np.float32)
            else:
                feature = (col - col_min) / (col_max - col_min)

        else:
            encoder = encoders.get(idx)
            col = col.reshape(-1, 1)
            if encoder is None:
                encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
                encoders[idx] = encoder
                feature = encoder.fit_transform(col)
            else:
                feature = encoder.transform(col)

        features.append(feature)

    return np.column_stack(features), labels, label_encoder, encoders, col_stats, y_stats


def prepare_ml_problem(train, test, info):
    train_X, train_y, label_encoder, encoders, col_stats, y_stats = feat_transform(train, info)

    test_X, test_y, _, _, _, _ = feat_transform(
        test,
        info,
        label_encoder=label_encoder,
        encoders=encoders,
        col_stats=col_stats,
        y_stats=y_stats,
    )

    total_train_num = train_X.shape[0]
    val_num = max(1, int(total_train_num / 9))
    total_train_idx = np.arange(total_train_num)
    rng = np.random.default_rng(_random_seed(info))
    rng.shuffle(total_train_idx)
    train_idx = total_train_idx[val_num:]
    val_idx = total_train_idx[:val_num]

    x_valid, y_valid = train_X[val_idx], train_y[val_idx]
    x_trains, y_trains = train_X[train_idx], train_y[train_idx]
    return x_trains, y_trains, x_valid, y_valid, test_X, test_y


def _safe_predict_proba(model, x, positive_class_count):
    if hasattr(model, 'predict_proba'):
        prob = model.predict_proba(x)
        if prob.ndim == 1:
            prob = prob.reshape(-1, 1)
        if prob.shape[1] == 1 and positive_class_count == 2:
            prob = np.hstack([1 - prob, prob])
        return prob
    pred = model.predict(x)
    if positive_class_count == 2:
        return np.column_stack([1 - pred, pred])
    return np.eye(positive_class_count)[pred.astype(int)]


def _weighted_f1(y_true, pred):
    return f1_score(y_true, pred, average='weighted')


def _evaluate_binary_classification(train, test, info):
    x_trains, y_trains, x_valid, y_valid, x_test, y_test = prepare_ml_problem(train, test, info)

    model_specs = [
        {'class': LogisticRegression, 'kwargs': {'max_iter': [500], 'solver': ['lbfgs']}},
        {'class': RandomForestClassifier, 'kwargs': {'n_estimators': [100], 'random_state': [42], 'n_jobs': [-1]}},
    ]

    best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores = [], [], [], [], []

    if len(np.unique(y_trains)) < 2:
        base_pred = np.full_like(y_test, fill_value=np.unique(y_trains)[0])
        score = {
            'name': 'ConstantPredictor',
            'binary_f1': float(f1_score(y_test, base_pred, average='binary', zero_division=0)),
            'roc_auc': 0.5,
            'weighted_f1': float(_weighted_f1(y_test, base_pred)),
            'accuracy': float(accuracy_score(y_test, base_pred)),
        }
        return [score], [score], [score], [score], [score]

    for model_spec in model_specs:
        model_class = model_spec['class']
        params = list(ParameterGrid(model_spec.get('kwargs', {}))) or [{}]
        model_repr = model_class.__name__
        results = []

        for param in params:
            try:
                model = model_class(**param)
                model.fit(x_trains, y_trains)
                pred = model.predict(x_valid)
                pred_prob = _safe_predict_proba(model, x_valid, 2)
                roc_auc = float(roc_auc_score(y_valid, pred_prob[:, 1]))
                results.append({
                    'name': model_repr,
                    'param': param,
                    'binary_f1': float(f1_score(y_valid, pred, average='binary', zero_division=0)),
                    'weighted_f1': float(_weighted_f1(y_valid, pred)),
                    'roc_auc': roc_auc,
                    'accuracy': float(accuracy_score(y_valid, pred)),
                })
            except Exception:
                continue

        if not results:
            continue

        results_df = pd.DataFrame(results)
        results_df['avg'] = results_df[['binary_f1', 'weighted_f1', 'roc_auc']].mean(axis=1)

        def _calc(best_param):
            model = model_class(**best_param)
            model.fit(x_trains, y_trains)
            pred = model.predict(x_test)
            pred_prob = _safe_predict_proba(model, x_test, 2)
            return {
                'name': model_repr,
                'binary_f1': float(f1_score(y_test, pred, average='binary', zero_division=0)),
                'roc_auc': float(roc_auc_score(y_test, pred_prob[:, 1])) if len(np.unique(y_test)) > 1 else 0.5,
                'weighted_f1': float(_weighted_f1(y_test, pred)),
                'accuracy': float(accuracy_score(y_test, pred)),
            }

        best_f1_scores.append(_calc(results_df.loc[results_df['binary_f1'].idxmax(), 'param']))
        best_weighted_scores.append(_calc(results_df.loc[results_df['weighted_f1'].idxmax(), 'param']))
        best_auroc_scores.append(_calc(results_df.loc[results_df['roc_auc'].idxmax(), 'param']))
        best_acc_scores.append(_calc(results_df.loc[results_df['accuracy'].idxmax(), 'param']))
        best_avg_scores.append(_calc(results_df.loc[results_df['avg'].idxmax(), 'param']))

    return best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores


def _evaluate_multi_classification(train, test, info):
    x_trains, y_trains, x_valid, y_valid, x_test, y_test = prepare_ml_problem(train, test, info)
    model_specs = [
        {'class': LogisticRegression, 'kwargs': {'max_iter': [500], 'solver': ['lbfgs'], 'multi_class': ['auto']}},
        {'class': RandomForestClassifier, 'kwargs': {'n_estimators': [100], 'random_state': [42], 'n_jobs': [-1]}},
    ]

    best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores = [], [], [], [], []
    class_count = len(np.unique(y_trains))

    for model_spec in model_specs:
        model_class = model_spec['class']
        params = list(ParameterGrid(model_spec.get('kwargs', {}))) or [{}]
        model_repr = model_class.__name__
        results = []

        for param in params:
            try:
                model = model_class(**param)
                model.fit(x_trains, y_trains)
                pred = model.predict(x_valid)
                pred_prob = _safe_predict_proba(model, x_valid, class_count)
                results.append({
                    'name': model_repr,
                    'param': param,
                    'macro_f1': float(f1_score(y_valid, pred, average='macro', zero_division=0)),
                    'weighted_f1': float(_weighted_f1(y_valid, pred)),
                    'roc_auc': float(roc_auc_score(np.eye(class_count)[y_valid], pred_prob, multi_class='ovr')),
                    'accuracy': float(accuracy_score(y_valid, pred)),
                })
            except Exception:
                continue

        if not results:
            continue

        results_df = pd.DataFrame(results)
        results_df['avg'] = results_df[['macro_f1', 'weighted_f1', 'roc_auc']].mean(axis=1)

        def _calc(best_param):
            model = model_class(**best_param)
            model.fit(x_trains, y_trains)
            pred = model.predict(x_test)
            pred_prob = _safe_predict_proba(model, x_test, class_count)
            return {
                'name': model_repr,
                'macro_f1': float(f1_score(y_test, pred, average='macro', zero_division=0)),
                'roc_auc': float(roc_auc_score(np.eye(class_count)[y_test], pred_prob, multi_class='ovr')),
                'weighted_f1': float(_weighted_f1(y_test, pred)),
                'accuracy': float(accuracy_score(y_test, pred)),
            }

        best_f1_scores.append(_calc(results_df.loc[results_df['macro_f1'].idxmax(), 'param']))
        best_weighted_scores.append(_calc(results_df.loc[results_df['weighted_f1'].idxmax(), 'param']))
        best_auroc_scores.append(_calc(results_df.loc[results_df['roc_auc'].idxmax(), 'param']))
        best_acc_scores.append(_calc(results_df.loc[results_df['accuracy'].idxmax(), 'param']))
        best_avg_scores.append(_calc(results_df.loc[results_df['avg'].idxmax(), 'param']))

    return best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores


def _evaluate_regression(train, test, info):
    x_trains, y_trains, x_valid, y_valid, x_test, y_test = prepare_ml_problem(train, test, info)
    protocol = get_mle_protocol(info, reference_values=y_test)
    y_trains = _transform_regression_target(y_trains, protocol)
    y_valid = _transform_regression_target(y_valid, protocol)
    y_test = _transform_regression_target(y_test, protocol)

    if XGBRegressor is None:
        raise ImportError(
            "Regression MLE requires xgboost. Install requirements-eval.txt "
            "before running Phase 6."
        )

    # Match the model family and search space used for the paper's MLE table.
    # `hist` is deterministic and works on CPU and GPU installations; users may
    # set LCATS_XGB_TREE_METHOD=gpu_hist for the legacy XGBoost GPU backend.
    model_specs = [{
        'class': XGBRegressor,
        'kwargs': {
            'n_estimators': [10, 50, 100],
            'min_child_weight': [1, 10],
            'max_depth': [5, 10, 20],
            'gamma': [0.0, 1.0],
            'objective': ['reg:squarederror'],
            'n_jobs': [-1],
            'random_state': [protocol["random_seed"]],
            'tree_method': [os.environ.get("LCATS_XGB_TREE_METHOD", "hist")],
        },
    }]

    best_r2_scores, best_rmse_scores = [], []
    for model_spec in model_specs:
        model_class = model_spec['class']
        params = list(ParameterGrid(model_spec.get('kwargs', {}))) or [{}]
        model_repr = model_class.__name__
        best_rmse = None
        best_r2 = None

        for param in params:
            try:
                model = model_class(**param)
                model.fit(x_trains, y_trains)
                valid_pred = model.predict(x_valid)
                valid_rmse = float(np.sqrt(mean_squared_error(y_valid, valid_pred)))
                valid_r2 = float(r2_score(y_valid, valid_pred))

                score = {
                    'name': model_repr,
                    'param': param,
                    'r2': valid_r2,
                    'RMSE': valid_rmse,
                }

                if best_rmse is None or score['RMSE'] < best_rmse['RMSE']:
                    best_rmse = score
                if best_r2 is None or score['r2'] > best_r2['r2']:
                    best_r2 = score
            except Exception:
                continue

        def _test_score(selected):
            model = model_class(**selected['param'])
            model.fit(x_trains, y_trains)
            pred = model.predict(x_test)
            return {
                'name': model_repr,
                'r2': float(r2_score(y_test, pred)),
                'explained_variance': float(explained_variance_score(y_test, pred)),
                'MAE': float(mean_absolute_error(y_test, pred)),
                'RMSE': float(np.sqrt(mean_squared_error(y_test, pred))),
            }

        if best_r2 is not None:
            best_r2_scores.append(_test_score(best_r2))
        if best_rmse is not None:
            best_rmse_scores.append(_test_score(best_rmse))

    return best_r2_scores, best_rmse_scores


_EVALUATORS = {
    'binclass': _evaluate_binary_classification,
    'multiclass': _evaluate_multi_classification,
    'regression': _evaluate_regression,
}


def get_evaluator(problem_type):
    return _EVALUATORS[problem_type]
