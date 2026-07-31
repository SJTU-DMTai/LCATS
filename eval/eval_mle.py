import pandas as pd
import os 
import sys

import json
from mle.mle import get_evaluator, get_mle_protocol

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings
warnings.filterwarnings("ignore")

import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--dataname', type=str, default='adult')
parser.add_argument('--model', type=str, default='real')
parser.add_argument('--path', type=str, default = None, help='The file path of the synthetic data')

args = parser.parse_args()

if __name__ == '__main__':

    dataname = args.dataname
    model = args.model
    
    if not args.path:
        train_path = f'synthetic/{dataname}/{model}.csv'
    else:
        train_path = args.path
    test_path = f'synthetic/{dataname}/test.csv'

    train = pd.read_csv(train_path).to_numpy()
    test = pd.read_csv(test_path).to_numpy()

    with open(f'data/{dataname}/info.json', 'r') as f:
        info = json.load(f)

    task_type = info['task_type']
    if task_type == 'regression':
        reference_path = f'data/{dataname}/train.csv'
        reference_df = pd.read_csv(reference_path)
        target_indices = info.get('target_col_idx', [])
        if len(target_indices) != 1:
            raise ValueError(
                f"Regression utility expects exactly one target column, got {target_indices}"
            )
        reference_target = pd.to_numeric(
            reference_df.iloc[:, int(target_indices[0])],
            errors='coerce',
        ).dropna()
        if reference_target.empty:
            raise ValueError(f"No numeric regression targets found in {reference_path}")
        info['_mle_reference_target_stats'] = {
            'min': float(reference_target.min()),
            'max': float(reference_target.max()),
            'std': float(reference_target.std(ddof=0)),
            'source': reference_path,
        }

    evaluator = get_evaluator(task_type)

    if task_type == 'regression':
        best_r2_scores, best_rmse_scores = evaluator(train, test, info)

        
        overall_scores = {}
        for score_name in ['best_r2_scores', 'best_rmse_scores']:
            overall_scores[score_name] = {}
            
            scores = eval(score_name)
            for method in scores:
                if not isinstance(method, dict):
                    continue
                method_data = dict(method)
                name = method_data.pop('name', f'method_{len(overall_scores[score_name])}')
                overall_scores[score_name][name] = method_data 
        overall_scores['evaluation_protocol'] = get_mle_protocol(info)

    else:
        best_f1_scores, best_weighted_scores, best_auroc_scores, best_acc_scores, best_avg_scores = evaluator(train, test, info)


        overall_scores = {}
        for score_name in ['best_f1_scores', 'best_weighted_scores', 'best_auroc_scores', 'best_acc_scores', 'best_avg_scores']:
            overall_scores[score_name] = {}
            
            scores = eval(score_name)
            for method in scores:
                if not isinstance(method, dict):
                    continue
                method_data = dict(method)
                name = method_data.pop('name', f'method_{len(overall_scores[score_name])}')
                overall_scores[score_name][name] = method_data 

    if not os.path.exists(f'eval/mle/{dataname}'):
        os.makedirs(f'eval/mle/{dataname}')
    
    save_path = f'eval/mle/{dataname}/{model}.json'
    with open(save_path, "w") as json_file:
        json.dump(overall_scores, json_file, indent=4, separators=(", ", ": "))

        
