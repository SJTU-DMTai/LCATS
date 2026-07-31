import numpy as np
import pandas as pd
import os
import sys
import json
import argparse

TYPE_TRANSFORM ={
    'float', np.float32,
    'str', str,
    'int', int
}

INFO_PATH = 'data/Info'

parser = argparse.ArgumentParser(description='process dataset')

# General configs
parser.add_argument('--dataname', type=str, default=None, help='Name of dataset.')
args = parser.parse_args()

def preprocess_beijing():
    with open(f'{INFO_PATH}/beijing.json', 'r') as f:
        info = json.load(f)

    data_path = info['raw_data_path']

    data_df = pd.read_csv(data_path)
    columns = data_df.columns

    data_df = data_df[columns[1:]]

    df_cleaned = data_df.dropna()
    df_cleaned.to_csv(info['data_path'], index=False)
    
def clean_and_overwrite_csv(df, path):
    """
    Remove rows containing '?' and overwrite the source CSV when needed.
    """
    initial_shape = df.shape[0]
    df_cleaned = df.replace('?', np.nan).dropna()
    
    final_shape = df_cleaned.shape[0]
    if initial_shape != final_shape:
        print(f"Removed {initial_shape - final_shape} invalid rows from {path}")
        df_cleaned.to_csv(path, index=False)
    return df_cleaned

def preprocess_news():
    """
    Load the prepared data/news/news.csv file.
    """
    with open(f'{INFO_PATH}/news.json', 'r') as f:
        info = json.load(f)

    data_save_path = 'data/news/news.csv'

    if not os.path.exists(data_save_path):
        raise FileNotFoundError(
            f"[news] Dataset not found: {data_save_path}"
        )

    data_df = pd.read_csv(data_save_path)
    data_df = clean_and_overwrite_csv(data_df, data_save_path)

    if 'url' in data_df.columns:
        data_df = data_df.drop('url', axis=1)

    columns = np.array(data_df.columns.tolist())

    if len(columns) >= 48:
        try:
            cat_columns1 = columns[list(range(12, 18))]
            cat_columns2 = columns[list(range(30, 38))]

            if set(cat_columns1).issubset(set(columns)) and set(cat_columns2).issubset(set(columns)):
                cat_col1 = data_df[cat_columns1].astype(int).to_numpy().argmax(axis=1)
                cat_col2 = data_df[cat_columns2].astype(int).to_numpy().argmax(axis=1)

                data_df = data_df.drop(cat_columns2, axis=1)
                data_df = data_df.drop(cat_columns1, axis=1)

                data_df['data_channel'] = cat_col1
                data_df['weekday'] = cat_col2

                data_df.to_csv(data_save_path, index=False)
        except Exception:
            pass

    info['data_path'] = data_save_path
    info['file_type'] = 'csv'
    info['header'] = 0
    info['test_path'] = None

    columns2 = np.array(data_df.columns.tolist())
    if len(columns2) >= 46:
        info['num_col_idx'] = list(range(45))
        info['target_col_idx'] = [45]
        if 'data_channel' in data_df.columns and 'weekday' in data_df.columns:
            dc_idx = data_df.columns.get_loc('data_channel')
            wd_idx = data_df.columns.get_loc('weekday')
            info['cat_col_idx'] = [int(dc_idx), int(wd_idx)]
        else:
            info['cat_col_idx'] = [46, 47]

    with open(f'{INFO_PATH}/news.json', 'w') as file:
        json.dump(info, file, indent=4)

def get_column_name_mapping(data_df, num_col_idx, cat_col_idx, target_col_idx, column_names=None):

    if not column_names:
        column_names = np.array(data_df.columns.tolist())

    idx_mapping = {}

    curr_num_idx = 0
    curr_cat_idx = len(num_col_idx)
    curr_target_idx = curr_cat_idx + len(cat_col_idx)

    for idx in range(len(column_names)):

        if idx in num_col_idx:
            idx_mapping[int(idx)] = curr_num_idx
            curr_num_idx += 1
        elif idx in cat_col_idx:
            idx_mapping[int(idx)] = curr_cat_idx
            curr_cat_idx += 1
        else:
            idx_mapping[int(idx)] = curr_target_idx
            curr_target_idx += 1

    inverse_idx_mapping = {}
    for k, v in idx_mapping.items():
        inverse_idx_mapping[int(v)] = k

    idx_name_mapping = {}

    for i in range(len(column_names)):
        idx_name_mapping[int(i)] = column_names[i]

    return idx_mapping, inverse_idx_mapping, idx_name_mapping

def train_val_test_split(data_df, cat_columns, num_train=0, num_test=0):
    total_num = data_df.shape[0]
    idx = np.arange(total_num)

    seed = 1234

    while True:
        np.random.seed(seed)
        np.random.shuffle(idx)

        train_idx = idx[:num_train]
        test_idx = idx[-num_test:]

        train_df = data_df.loc[train_idx]
        test_df = data_df.loc[test_idx]

        flag = 0
        for i in cat_columns:
            if len(set(train_df[i])) != len(set(data_df[i])):
                flag = 1
                break

        if flag == 0:
            break
        else:
            seed += 1

    return train_df, test_df, seed

def _load_dataset_csv_only(name: str) -> pd.DataFrame:
    """
    Load data/{name}/{name}.csv or data/{name}/train.csv.
    """
    csv_same_name = f'data/{name}/{name}.csv'
    csv_train = f'data/{name}/train.csv'

    if os.path.exists(csv_same_name):
        path = csv_same_name
    elif os.path.exists(csv_train):
        path = csv_train
    else:
        raise FileNotFoundError(
            f"[{name}] Dataset CSV not found:\n"
            f"  1) {csv_same_name}\n"
            f"  2) {csv_train}\n"
        )

    df = pd.read_csv(path, header=0)
    df = clean_and_overwrite_csv(df, path)
    return df

def process_data(name):

    if name == 'news':
        preprocess_news()
    elif name == 'beijing':
        preprocess_beijing()

    with open(f'{INFO_PATH}/{name}.json', 'r') as f:
        info = json.load(f)

    # ============================
    # ============================
    data_df = _load_dataset_csv_only(name)

    info['file_type'] = 'csv'
    info['header'] = 0
    info['test_path'] = None
    csv_same_name = f'data/{name}/{name}.csv'
    info['data_path'] = csv_same_name if os.path.exists(csv_same_name) else f'data/{name}/train.csv'

    num_data = data_df.shape[0]

    column_names = info['column_names'] if info['column_names'] else data_df.columns.tolist()

    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']

    idx_mapping, inverse_idx_mapping, idx_name_mapping = get_column_name_mapping(
        data_df, num_col_idx, cat_col_idx, target_col_idx, column_names
    )

    num_columns = [column_names[i] for i in num_col_idx]
    cat_columns = [column_names[i] for i in cat_col_idx]
    target_columns = [column_names[i] for i in target_col_idx]

    num_train = int(num_data * 0.9)
    num_test = num_data - num_train
    train_df, test_df, seed = train_val_test_split(data_df, cat_columns, num_train, num_test)

    train_df.columns = range(len(train_df.columns))
    test_df.columns = range(len(test_df.columns))

    print(name, train_df.shape, test_df.shape, data_df.shape)

    col_info = {}

    for col_idx in num_col_idx:
        col_info[col_idx] = {}
        col_info[col_idx]['type'] = 'numerical'
        col_info[col_idx]['max'] = float(train_df[col_idx].max())
        col_info[col_idx]['min'] = float(train_df[col_idx].min())

    for col_idx in cat_col_idx:
        col_info[col_idx] = {}
        col_info[col_idx]['type'] = 'categorical'
        col_info[col_idx]['categorizes'] = list(set(train_df[col_idx]))

    for col_idx in target_col_idx:
        if info['task_type'] == 'regression':
            col_info[col_idx] = {}
            col_info[col_idx]['type'] = 'numerical'
            col_info[col_idx]['max'] = float(train_df[col_idx].max())
            col_info[col_idx]['min'] = float(train_df[col_idx].min())
        else:
            col_info[col_idx] = {}
            col_info[col_idx]['type'] = 'categorical'
            col_info[col_idx]['categorizes'] = list(set(train_df[col_idx]))

    info['column_info'] = col_info

    train_df.rename(columns=idx_name_mapping, inplace=True)
    test_df.rename(columns=idx_name_mapping, inplace=True)

    for col in num_columns:
        train_df.loc[train_df[col] == '?', col] = np.nan
    for col in cat_columns:
        train_df.loc[train_df[col] == '?', col] = 'nan'
    for col in num_columns:
        test_df.loc[test_df[col] == '?', col] = np.nan
    for col in cat_columns:
        test_df.loc[test_df[col] == '?', col] = 'nan'

    X_num_train = train_df[num_columns].to_numpy().astype(np.float32)
    X_cat_train = train_df[cat_columns].to_numpy()
    y_train = train_df[target_columns].to_numpy()

    X_num_test = test_df[num_columns].to_numpy().astype(np.float32)
    X_cat_test = test_df[cat_columns].to_numpy()
    y_test = test_df[target_columns].to_numpy()

    save_dir = f'data/{name}'
    np.save(f'{save_dir}/X_num_train.npy', X_num_train)
    np.save(f'{save_dir}/X_cat_train.npy', X_cat_train)
    np.save(f'{save_dir}/y_train.npy', y_train)

    np.save(f'{save_dir}/X_num_test.npy', X_num_test)
    np.save(f'{save_dir}/X_cat_test.npy', X_cat_test)
    np.save(f'{save_dir}/y_test.npy', y_test)

    train_df[num_columns] = train_df[num_columns].astype(np.float32)
    test_df[num_columns] = test_df[num_columns].astype(np.float32)

    train_df.to_csv(f'{save_dir}/train.csv', index=False)
    test_df.to_csv(f'{save_dir}/test.csv', index=False)

    if not os.path.exists(f'synthetic/{name}'):
        os.makedirs(f'synthetic/{name}')

    train_df.to_csv(f'synthetic/{name}/real.csv', index=False)
    test_df.to_csv(f'synthetic/{name}/test.csv', index=False)

    print('Numerical', X_num_train.shape)
    print('Categorical', X_cat_train.shape)

    info['column_names'] = column_names
    info['train_num'] = train_df.shape[0]
    info['test_num'] = test_df.shape[0]

    info['idx_mapping'] = idx_mapping
    info['inverse_idx_mapping'] = inverse_idx_mapping
    info['idx_name_mapping'] = idx_name_mapping

    metadata = {'columns': {}}
    task_type = info['task_type']
    num_col_idx = info['num_col_idx']
    cat_col_idx = info['cat_col_idx']
    target_col_idx = info['target_col_idx']

    for i in num_col_idx:
        metadata['columns'][i] = {}
        metadata['columns'][i]['sdtype'] = 'numerical'
        metadata['columns'][i]['computer_representation'] = 'Float'

    for i in cat_col_idx:
        metadata['columns'][i] = {}
        metadata['columns'][i]['sdtype'] = 'categorical'

    if task_type == 'regression':
        for i in target_col_idx:
            metadata['columns'][i] = {}
            metadata['columns'][i]['sdtype'] = 'numerical'
            metadata['columns'][i]['computer_representation'] = 'Float'
    else:
        for i in target_col_idx:
            metadata['columns'][i] = {}
            metadata['columns'][i]['sdtype'] = 'categorical'

    info['metadata'] = metadata

    with open(f'{save_dir}/info.json', 'w') as file:
        json.dump(info, file, indent=4)

    print(f'Processing and Saving {name} Successfully!')

    print(name)
    print('Total', info['train_num'] + info['test_num'])
    print('Train', info['train_num'])
    print('Test', info['test_num'])
    if info['task_type'] == 'regression':
        num = len(info['num_col_idx'] + info['target_col_idx'])
        cat = len(info['cat_col_idx'])
    else:
        cat = len(info['cat_col_idx'] + info['target_col_idx'])
        num = len(info['num_col_idx'])
    print('Num', num)
    print('Cat', cat)

if __name__ == "__main__":

    if args.dataname:
        process_data(args.dataname)
    else:
        for name in ['adult', 'default', 'shoppers', 'magic', 'beijing', 'news']:
            process_data(name)
