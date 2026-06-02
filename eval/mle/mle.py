import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import ParameterGrid


def feat_transform(data, info, label_encoder=None, encoders=None, cmax=None, cmin=None):
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder

    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']

    num_cols = len(num_col_idx + cat_col_idx + target_col_idx)
    features = []

    if encoders is None:
        encoders = {}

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
                labels = col.astype(np.float32)
            continue

        if idx in num_col_idx:
            col = col.astype(np.float32)
            col_min = col.min() if cmin is None else cmin
            col_max = col.max() if cmax is None else cmax
            if col_max == col_min:
                feature = np.zeros_like(col, dtype=np.float32)
            elif col_min >= 0 and col_max >= 1e3:
                feature = np.log(np.maximum(col, 1e-2))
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

    return np.column_stack(features), labels, label_encoder, encoders, cmax, cmin


def prepare_ml_problem(train, test, info):
    train_X, train_y, label_encoder, encoders, cmax, cmin = feat_transform(train, info)
    test_X, test_y, _, _, _, _ = feat_transform(test, info, label_encoder, encoders, cmax, cmin)

    total_train_num = train_X.shape[0]
    val_num = max(1, int(total_train_num / 9))
    total_train_idx = np.arange(total_train_num)
    np.random.seed(42)
    np.random.shuffle(total_train_idx)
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
    x_trains, y_trains, _, _, x_test, y_test = prepare_ml_problem(train, test, info)
    model_specs = [
        {'class': LinearRegression, 'kwargs': {}},
        {'class': RandomForestRegressor, 'kwargs': {'n_estimators': [100], 'random_state': [42], 'n_jobs': [-1]}},
    ]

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
                pred = model.predict(x_test)
                score = {
                    'name': model_repr,
                    'r2': float(r2_score(y_test, pred)),
                    'explained_variance': float(r2_score(y_test, pred)),
                    'MAE': float(np.mean(np.abs(y_test - pred))),
                    'RMSE': float(np.sqrt(mean_squared_error(y_test, pred))),
                }
                if best_rmse is None or score['RMSE'] < best_rmse['RMSE']:
                    best_rmse = score
                if best_r2 is None or score['r2'] > best_r2['r2']:
                    best_r2 = score
            except Exception:
                continue

        if best_r2 is not None:
            best_r2_scores.append(best_r2)
        if best_rmse is not None:
            best_rmse_scores.append(best_rmse)

    return best_r2_scores, best_rmse_scores


_EVALUATORS = {
    'binclass': _evaluate_binary_classification,
    'multiclass': _evaluate_multi_classification,
    'regression': _evaluate_regression,
}


def get_evaluator(problem_type):
    return _EVALUATORS[problem_type]
