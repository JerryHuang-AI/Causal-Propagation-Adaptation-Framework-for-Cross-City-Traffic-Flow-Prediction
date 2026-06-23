from tkinter import S
import torch
import numpy as np
import os
from .data import MyDataLoader
import sys

class StandardScaler:
    """
    Standard the input
    """
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def transform(self, data):
        return (data - self.mean) / self.std

    def inverse_transform(self, data):
        return (data * self.std) + self.mean


def _ensure_pems03_node_ids(adj_csv_path):
    """PEMS03.csv 使用原始传感器 ID，映射到 0..N-1。"""
    id_file = os.path.join(os.path.dirname(adj_csv_path), "PEMS03_node_ids.txt")
    if os.path.exists(id_file):
        return id_file
    import csv

    ids = set()
    with open(adj_csv_path, "r") as f:
        f.readline()
        for row in csv.reader(f):
            if len(row) == 3:
                ids.add(int(row[0]))
                ids.add(int(row[1]))
    with open(id_file, "w") as f:
        for nid in sorted(ids):
            f.write(f"{nid}\n")
    print(f"Wrote PEMS03 node id map ({len(ids)} nodes): {id_file}")
    return id_file


def load_all_adj(device):

    adj_pems04 = get_adjacency_matrix(distance_df_filename="./data/PEMS04/PEMS04.csv", num_of_vertices=307)
    adj_pems07 = get_adjacency_matrix(distance_df_filename="./data/PEMS07/PEMS07.csv", num_of_vertices=883)
    adj_pems08 = get_adjacency_matrix(distance_df_filename="./data/PEMS08/PEMS08.csv", num_of_vertices=170)

    return torch.tensor(adj_pems04).to(device), torch.tensor(adj_pems07).to(device), torch.tensor(adj_pems08).to(device)


def load_data(args, scaler=None, visualize=False, distribution=False):
    DATA_PATHS = {
        "3": {"feat": "./data/PEMS03/PEMS03.npz", "adj": "./data/PEMS03/PEMS03.csv"},
        "4": {"feat": "./data/PEMS04/PEMS04.npz", "adj": "./data/PEMS04/PEMS04.csv"},
        "7": {"feat": "./data/PEMS07/PEMS07.npz", "adj": "./data/PEMS07/PEMS07.csv"},
        "8": {"feat": "./data/PEMS08/PEMS08.npz", "adj": "./data/PEMS08/PEMS08.csv"},
        "METRA-LA": {"feat": "./data/METRA-LA/METRA-LA.npz", "adj": "./data/METRA-LA/METRA-LA.csv"},
        "PEMS-BAY": {"feat": "./data/PEMS-BAY/PEMS-BAY.npz", "adj": "./data/PEMS-BAY/PEMS-BAY.csv"},
    }
    time = False

    if args.dataset == '3':
        feat_dir = DATA_PATHS['3']['feat']
        adj_dir = DATA_PATHS['3']['adj']
        num_of_vertices = 358

    elif args.dataset == '4':
        feat_dir = DATA_PATHS['4']['feat']
        adj_dir = DATA_PATHS['4']['adj']
        num_of_vertices = 307

    elif args.dataset == '7':
        feat_dir = DATA_PATHS['7']['feat']
        adj_dir = DATA_PATHS['7']['adj']
        num_of_vertices = 883

    elif args.dataset == '8':
        feat_dir = DATA_PATHS['8']['feat']
        adj_dir = DATA_PATHS['8']['adj']
        num_of_vertices = 170

    elif args.dataset == 'METRA-LA':
        feat_dir = DATA_PATHS['METRA-LA']['feat']
        adj_dir = DATA_PATHS['METRA-LA']['adj']
        num_of_vertices = 207

    elif args.dataset == 'PEMS-BAY':
        feat_dir = DATA_PATHS['PEMS-BAY']['feat']
        adj_dir = DATA_PATHS['PEMS-BAY']['adj']
        num_of_vertices = 325
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}. Supported datasets: {list(DATA_PATHS.keys())}")

    train_X, train_Y, val_X, val_Y, test_X, test_Y, max_speed, scaler = load_graphdata_channel1(args, feat_dir, time, scaler, visualize=visualize)
    train_dataloader = MyDataLoader(torch.FloatTensor(train_X), torch.FloatTensor(train_Y),
                                    batch_size=args.batch_size, shuffle=True)
    val_dataloader = MyDataLoader(torch.FloatTensor(val_X), torch.FloatTensor(val_Y), batch_size=args.batch_size)
    test_dataloader = MyDataLoader(torch.FloatTensor(test_X), torch.FloatTensor(test_Y), batch_size=args.batch_size)
    if args.dataset == "3":
        pems03_id_file = _ensure_pems03_node_ids(adj_dir)
        adj = get_adjacency_matrix(
            distance_df_filename=adj_dir,
            num_of_vertices=num_of_vertices,
            id_filename=pems03_id_file,
        )
    else:
        adj = get_adjacency_matrix(distance_df_filename=adj_dir, num_of_vertices=num_of_vertices)

    # 在此调用基于整个训练集窗口构建的Granger因果图，并输出统计信息（仍返回静态邻接）
    # 固定文件读写：<数据集目录>/granger_causal_graph.pt
    from granger_causal_graph import GrangerCausalGraph
    x_tensor = torch.as_tensor(train_X, dtype=torch.float32)  # [samples, seq_len, nodes, components] or [samples, seq_len, nodes]
    print(f"Input data shape for Granger Causal Graph: {x_tensor.shape}")
    # Recover the continuous training time series from stride-1 sliding windows.
    # Each window train_X[i] = train_data[i:i+seq_len]; train_X[:, 0, :] gives train_data[:N_samples],
    # then we append the tail of the last window to keep the full series available to Granger.
    if x_tensor.dim() == 4:
        x_tensor = x_tensor[..., 1]  # select the low-frequency component as in the prior pipeline
        print(f"Selected low-frequency component, new shape: {x_tensor.shape}")
    if x_tensor.dim() == 3:
        head = x_tensor[:, 0, :]
        tail = x_tensor[-1, 1:, :] if x_tensor.size(0) > 0 else x_tensor.new_zeros(0, x_tensor.size(-1))
        x_tensor = torch.cat([head, tail], dim=0)
        print(f"Recovered continuous time series, new shape: {x_tensor.shape}")
    causal_k_hop = int(getattr(args, "causal_k_hop", 2))
    causal_max_lag = int(getattr(args, "causal_max_lag", 12))
    graph_file_path = os.path.join(
        os.path.dirname(adj_dir),
        f"granger_causal_graph_khop{causal_k_hop}_lag{causal_max_lag}.pt"
    )
    if os.path.exists(graph_file_path):
        print(f"Load Granger causal graph file: {graph_file_path}")
        causal_adj_tensor = torch.load(graph_file_path, map_location='cpu').float()
    else:
        print(f"Granger graph file not found, building and saving to: {graph_file_path}")
        granger_builder = GrangerCausalGraph(
            num_nodes=num_of_vertices,
            max_lag=causal_max_lag,
            significance_level=0.05,
            enable_cache=False,
            k_hop=causal_k_hop
        )
        with torch.no_grad():
            causal_adj_tensor = granger_builder(x_tensor, adj_matrix=adj).float()  # [N, N]
        torch.save(causal_adj_tensor.cpu(), graph_file_path)
        print(f"Saved Granger causal graph file: {graph_file_path}")
    density = (causal_adj_tensor > 1e-6).float().mean().item()
    # 统计因果图的边数
    causal_edge_count = torch.sum(causal_adj_tensor > 1e-6).item()
    print(f"Causal Graph Density: {density:.4f}, Edge Count: {causal_edge_count}")

    return train_dataloader, val_dataloader, test_dataloader, causal_adj_tensor, torch.tensor(adj), scaler

def get_adjacency_matrix(distance_df_filename, num_of_vertices,
                         type_='connectivity', id_filename=None):
    '''
    Parameters
    ----------
    distance_df_filename: str, path of the csv file contains edges information
    num_of_vertices: int, the number of vertices
    type_: str, {connectivity, distance}
    Returns
    ----------
    A: np.ndarray, adjacency matrix
    '''
    import csv

    A = np.zeros((int(num_of_vertices), int(num_of_vertices)),
                 dtype=np.float32)

    if id_filename:
        with open(id_filename, 'r') as f:
            id_dict = {int(i): idx
                       for idx, i in enumerate(f.read().strip().split('\n'))}
        with open(distance_df_filename, 'r') as f:
            f.readline()
            reader = csv.reader(f)
            for row in reader:
                if len(row) != 3:
                    continue
                i, j, distance = int(row[0]), int(row[1]), float(row[2])
                A[id_dict[i], id_dict[j]] = 1
                A[id_dict[j], id_dict[i]] = 1
        return A

    # Fills cells in the matrix with distances.
    with open(distance_df_filename, 'r') as f:
        f.readline()
        reader = csv.reader(f)
        for row in reader:
            if len(row) != 3:
                continue
            i, j, distance = int(row[0]), int(row[1]), float(row[2])
            if type_ == 'connectivity':
                A[i, j] = 1
                A[j, i] = 1
            elif type == 'distance':
                A[i, j] = 1 / distance
                A[j, i] = 1 / distance
            else:
                raise ValueError("type_ error, must be "
                                 "connectivity or distance!")
    return A

def load_distribution(feat_dir):
    file_data = np.load(feat_dir)
    data = file_data['data']
    where_are_nans = np.isnan(data)
    data[where_are_nans] = 0
    where_are_nans = (data != data)
    data[where_are_nans] = 0
    data = data[:, :, 0]  # flow only
    data = np.array(data)

    return data


def load_graphdata_channel1(args, feat_dir, time, scaler=None, visualize=False):
    """
        dir: ./data/PEMS04/PEMS04.npz, shape: (16992, 307, 3) 59 days, 2018, 1.1 - 2.28 , [flow, occupy, speed]  24%
        dir: ./data/PEMS07/PEMS07.npz, shape: (28224, 883, 1) 98 days, 2017, 5.1 - 8.31 , [flow]                 14%
        dir: ./data/PEMS08/PEMS08.npz, shape: (17856, 170, 3) 62 days, 2016, 7.1 - 8.31 , [flow, occupy, speed]  23%
    """
    file_data = np.load(feat_dir)
    data = file_data['data']  # shape: (T, N) or (T, N, features)
    where_are_nans = np.isnan(data)
    data[where_are_nans] = 0
    where_are_nans = (data != data)
    data[where_are_nans] = 0
    
    # 处理不同维度的数据
    if len(data.shape) == 3:
        # 3维数据：只取第一个特征（flow）
        data = data[:, :, 0]  # 形状变为 (T, N)
    elif len(data.shape) == 2:
        # 2维数据：已经是 (T, N) 格式，直接使用
        pass
    else:
        raise ValueError(f"Unsupported data shape: {data.shape}")
    
    print(f"Data loaded with shape: {data.shape}")  # 调试信息

    if time:
        num_data, num_sensor = data.shape
        data = np.expand_dims(data, axis=-1)
        data = data.tolist()

        for i in range(num_data):
            time = (i % 288) / 288
            for j in range(num_sensor):
                data[i][j].append(time)

        data = np.array(data)

    max_val = np.max(data)
    time_len = data.shape[0]
    seq_len = args.seq_len
    pre_len = args.pre_len
    split_ratio = args.split_ratio
    train_size = int(time_len * split_ratio)
    val_size = int(time_len * (1 - split_ratio) / 3)
    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:time_len]

    if args.labelrate != 100:
        # 固定取7天的数据量 (7天 * 24小时 * 12个时间步/小时 = 2016个时间步)
        days_to_use = 10
        time_steps_per_day = 24 * 12  # 假设每5分钟一个时间步
        new_train_size = days_to_use * time_steps_per_day
        
        # 确保不超过总数据量
        if new_train_size > train_size:
            new_train_size = train_size
            
        # 从开头取数据，保证数据连续性
        train_data = train_data[:new_train_size]

    train_X, train_Y, val_X, val_Y, test_X, test_Y = list(), list(), list(), list(), list(), list()

    for i in range(len(train_data) - seq_len - pre_len):
        train_X.append(np.array(train_data[i: i + seq_len]))
        train_Y.append(np.array(train_data[i + seq_len: i + seq_len + pre_len]))  # 使用原始数据作为 Y
    for i in range(len(val_data) - seq_len - pre_len):
        val_X.append(np.array(val_data[i: i + seq_len]))
        val_Y.append(np.array(val_data[i + seq_len: i + seq_len + pre_len]))  # 使用原始数据作为 Y
    for i in range(len(test_data) - seq_len - pre_len):
        test_X.append(np.array(test_data[i: i + seq_len]))
        test_Y.append(np.array(test_data[i + seq_len: i + seq_len + pre_len]))  # 使用原始数据作为 Y

    if visualize:
        test_X = test_X[-288:]
        test_Y = test_Y[-288:]

    if args.labelrate != 0:
        train_X = np.array(train_X)
        train_Y = np.array(train_Y)
    val_X = np.array(val_X)
    val_Y = np.array(val_Y)
    test_X = np.array(test_X)
    test_Y = np.array(test_Y)

    if args.labelrate != 0:
        max_xtrain = np.max(train_X)
        max_ytrain = np.max(train_Y)
    max_xval = np.max(val_X)
    max_yval = np.max(val_Y)
    max_xtest = np.max(test_X)
    max_ytest = np.max(test_Y)

    if args.labelrate != 0:
        min_xtrain = np.min(train_X)
        min_ytrain = np.min(train_Y)
    min_xval = np.min(val_X)
    min_yval = np.min(val_Y)
    min_xtest = np.min(test_X)
    min_ytest = np.min(test_Y)

    if args.labelrate != 0:
        max_speed = max(max_xtrain, max_ytrain, max_xval, max_yval, max_xtest, max_ytest)
        min_speed = min(min_xtrain, min_ytrain, min_xval, min_yval, min_xtest, min_ytest)

        # X: per-channel scaler (C=3 at last dim)
        x_mean = train_X.mean(axis=(0, 1, 2))  # shape [3]
        x_std = train_X.std(axis=(0, 1, 2))
        x_std = np.where(x_std == 0, 1.0, x_std)
        x_scaler = StandardScaler(mean=x_mean, std=x_std)
        train_X = x_scaler.transform(train_X)

        # Y: separate scalar scaler based on train_Y only
        y_mean = float(train_Y.mean())
        y_std = float(train_Y.std()) if float(train_Y.std()) > 0 else 1.0
        scaler = StandardScaler(mean=y_mean, std=y_std)
        train_Y = scaler.transform(train_Y)
    else:
        max_speed = max(max_xval, max_yval, max_xtest, max_ytest)
        min_speed = min(min_xval, min_yval, min_xtest, min_ytest)

        # Even when no train labels, still scale X per-channel using val as reference
        x_mean = val_X.mean(axis=(0, 1, 2))
        x_std = val_X.std(axis=(0, 1, 2))
        x_std = np.where(x_std == 0, 1.0, x_std)
        x_scaler = StandardScaler(mean=x_mean, std=x_std)

    # Apply X scaler to val/test (and train if not already)
    val_X = x_scaler.transform(val_X)
    test_X = x_scaler.transform(test_X)
    if args.labelrate == 0:
        train_X = x_scaler.transform(train_X)

    # Apply Y scaler to val/test
    val_Y = scaler.transform(val_Y)
    test_Y = scaler.transform(test_Y)

    if args.labelrate != 0:
        max_xtrain = np.max(train_X)
        max_ytrain = np.max(train_Y)
    max_xval = np.max(val_X)
    max_yval = np.max(val_Y)
    max_xtest = np.max(test_X)
    max_ytest = np.max(test_Y)

    if args.labelrate != 0:
        min_xtrain = np.min(train_X)
        min_ytrain = np.min(train_Y)
    min_xval = np.min(val_X)
    min_yval = np.min(val_Y)
    min_xtest = np.min(test_X)
    min_ytest = np.min(test_Y)

    if args.labelrate != 0:
        max_speed = max(max_xtrain, max_ytrain, max_xval, max_yval, max_xtest, max_ytest)
        min_speed = min(min_xtrain, min_ytrain, min_xval, min_yval, min_xtest, min_ytest)

    else:
        max_speed = max(max_xval, max_yval, max_xtest, max_ytest)
        min_speed = min(min_xval, min_yval, min_xtest, min_ytest)

    print("train.shape", train_X.shape)
    return train_X, train_Y, val_X, val_Y, test_X, test_Y, max_val, scaler

def get_dataloaders_from_index_data(args, data_dir, tod=False, dow=False, dom=False, batch_size=64, log=None):
    """
    Load data from npz file and create dataloaders based on index files.
    Data directories and shapes:
        dir: ./data/PEMS04/PEMS04.npz, shape: (16992, 307, 3) 59 days, 2018, 1.1 - 2.28 , [flow, occupy, speed]  24%
        dir: ./data/PEMS07/PEMS07.npz, shape: (28224, 883, 1) 98 days, 2017, 5.1 - 8.31 , [flow]                 14%
        dir: ./data/PEMS08/PEMS08.npz, shape: (17856, 170, 3) 62 days, 2016, 7.1 - 8.31 , [flow, occupy, speed]  23%
    """
    file_data = np.load(data_dir)
    data = file_data['data'].astype(np.float32)  # shape: (T, N) or (T, N, features)
    where_are_nans = np.isnan(data)
    data[where_are_nans] = 0
    where_are_nans = (data != data)
    data[where_are_nans] = 0
    print(f"Data loaded with shape: {data.shape}")  # 调试信息
    # 处理不同维度的数据
    if len(data.shape) == 3:
        # 3维数据：只取第一个特征（flow）
        data = data[:, :, 0]  # 形状变为 (T, N)
    elif len(data.shape) == 2:
        # 2维数据：已经是 (T, N) 格式，直接使用
        pass
    else:
        raise ValueError(f"Unsupported data shape: {data.shape}")
    
    print(f"Data loaded with shape: {data.shape}")  # 调试信息

    index_dir = os.path.dirname(data_dir)
    index = np.load(os.path.join(index_dir, "index.npz"))
    
    train_index = index["train"]  # (num_samples, 3)
    val_index = index["val"]
    test_index = index["test"]
    
    # Print first few index entries to understand the structure
    print_log(f"Train Index Sample (first 5): {train_index[:5]}", log=log)
    print_log(f"Val Index Sample (first 5): {val_index[:5]}", log=log)
    print_log(f"Test Index Sample (first 5): {test_index[:5]}", log=log)
    
    # Check if the step size is 1 for consecutive samples in train_index
   # Check if the step size is 1 for consecutive samples in train_index
    if len(train_index) > 1:
        step_sizes = np.diff(train_index[:, 0])
        print_log(f"Step sizes between consecutive train samples (first 5): {step_sizes[:5]}", log=log)

    # 根据 labelrate 参数选择训练数据范围，不满 100% 则限制为 10 天
    if args.labelrate < 100:
        max_train_time_steps = 10 * 288  # 10 days * 288 steps per day
    else:
        max_train_time_steps = 1000 * 288  # 默认值，足够大以包含所有数据
    train_mask = train_index[:, 0] < max_train_time_steps
    train_index_limited = train_index[train_mask]
    
    if len(train_index_limited) > 0:
        x_train_index = vrange(train_index_limited[:, 0], train_index_limited[:, 1])
        y_train_index = vrange(train_index_limited[:, 1], train_index_limited[:, 2])
    else:
        # If no samples fall within 1 day, take the first few samples
        x_train_index = vrange(train_index[:1, 0], train_index[:1, 1])
        y_train_index = vrange(train_index[:1, 1], train_index[:1, 2])
    
    x_val_index = vrange(val_index[:, 0], val_index[:, 1])
    y_val_index = vrange(val_index[:, 1], val_index[:, 2])
    x_test_index = vrange(test_index[:, 0], test_index[:, 1])
    y_test_index = vrange(test_index[:, 1], test_index[:, 2])

    # Ensure indices are within bounds when accessing data
    x_train = data[x_train_index]
    y_train = data[y_train_index]
    x_val = data[x_val_index]
    y_val = data[y_val_index]
    x_test = data[x_test_index] 
    y_test = data[y_test_index]

    # 直接标准化原始输入序列
    if x_train.size > 0:
        x_mean = x_train.mean(axis=(0, 1, 2))
        x_std = x_train.std(axis=(0, 1, 2))
    else:
        x_mean = x_val.mean(axis=(0, 1, 2)) if x_val.size > 0 else 0.0
        x_std = x_val.std(axis=(0, 1, 2)) if x_val.size > 0 else 1.0
    x_std = np.where(x_std == 0, 1.0, x_std)
    x_scaler = StandardScaler(mean=x_mean, std=x_std)

    if x_train.size > 0:
        x_train = x_scaler.transform(x_train)
    if x_val.size > 0:
        x_val = x_scaler.transform(x_val)
    if x_test.size > 0:
        x_test = x_scaler.transform(x_test)

    # Y 使用独立标量 scaler（基于训练标签；若无则用验证/测试回退）
    if y_train.size > 0:
        y_mean = float(y_train.mean())
        y_std = float(y_train.std()) if float(y_train.std()) > 0 else 1.0
    elif y_val.size > 0:
        y_mean = float(y_val.mean())
        y_std = float(y_val.std()) if float(y_val.std()) > 0 else 1.0
    else:
        y_mean, y_std = 0.0, 1.0
    scaler = StandardScaler(mean=y_mean, std=y_std)
    if y_train.size > 0:
        y_train = scaler.transform(y_train)
    if y_val.size > 0:
        y_val = scaler.transform(y_val)
    if y_test.size > 0:
        y_test = scaler.transform(y_test)

    print_log(f"Trainset:\tx-{x_train.shape}\ty-{y_train.shape}", log=log)
    print_log(f"Valset:  \tx-{x_val.shape}  \ty-{y_val.shape}", log=log)
    print_log(f"Testset:\tx-{x_test.shape}\ty-{y_test.shape}", log=log)

    max_val = np.max(data) if data.size > 0 else 0

    return x_train, y_train, x_val, y_val, x_test, y_test, max_val, scaler


'''
def masked_loss(y_pred, y_true):
    mask_true = (y_true > 0.01).float()
    mask_pred = (y_pred > 0.01).float()
    mask = torch.mul(mask_true, mask_pred)
    mask /= mask.mean()
    mae_loss = torch.abs(y_pred - y_true)
    mse_loss = torch.square(y_pred - y_true)
    mape_loss = mae_loss / y_true
    mae_loss = mae_loss * mask
    mse_loss = mse_loss * mask
    mape_loss = mape_loss * mask
    mae_loss[mae_loss != mae_loss] = 0
    mse_loss[mse_loss != mse_loss] = 0
    mape_loss[mape_loss != mape_loss] = 0

    return mae_loss.mean(), torch.sqrt(mse_loss.mean()), mape_loss.mean()
'''

def masked_loss(preds, labels, null_val=0.0, mape_threshold=5.0):
    """MAE/RMSE 原单位；单块张量的 MAPE 为百分比（×100）。"""
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels != null_val
    mask = mask.float()
    mask /= torch.mean(mask).clamp(min=1e-8)
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    mae_loss = torch.abs(preds - labels)
    mse_loss = torch.square(preds - labels)
    mape_loss = torch.abs(preds - labels) / torch.abs(labels).clamp(min=1e-8)
    mae_loss = mae_loss * mask
    mse_loss = mse_loss * mask
    mape_mask = mask * (torch.abs(labels) > mape_threshold).float()
    mape_mask = mape_mask / torch.mean(mape_mask).clamp(min=1e-8)
    mape_loss = mape_loss * mape_mask
    mae_loss = torch.where(torch.isnan(mae_loss), torch.zeros_like(mae_loss), mae_loss)
    mse_loss = torch.where(torch.isnan(mse_loss), torch.zeros_like(mse_loss), mse_loss)
    mape_loss = torch.where(torch.isnan(mape_loss), torch.zeros_like(mape_loss), mape_loss)
    return mae_loss.mean(), torch.sqrt(mse_loss.mean()), mape_loss.mean() * 100.0


def horizon_mape_percent(preds, labels, null_val=0.0, mape_threshold=5.0):
    """按预测步长逐列 MAPE（%），与论文表一致：全测试集 pooled 后逐步计算。

    preds/labels: [B, T, N]；返回长度 T 的 list，单位 %。
    """
    preds = torch.as_tensor(preds, dtype=torch.float32)
    labels = torch.as_tensor(labels, dtype=torch.float32)
    num_steps = preds.size(1)
    mapes = []
    for h in range(num_steps):
        p = preds[:, h, :].reshape(-1)
        l = labels[:, h, :].reshape(-1)
        if np.isnan(null_val):
            valid = ~torch.isnan(l)
        else:
            valid = l != null_val
        valid = valid & (torch.abs(l) > mape_threshold)
        if valid.sum() == 0:
            mapes.append(float("nan"))
            continue
        ape = torch.abs(p[valid] - l[valid]) / torch.abs(l[valid])
        mapes.append((ape.mean() * 100.0).item())
    return mapes


def print_mape_table(mapes, title="MAPE (%, |y|>5)"):
    """逐步 MAPE + 12 步算术平均（与论文表口径一致）。"""
    m = np.asarray(mapes, dtype=np.float64)
    avg12 = float(np.nanmean(m))
    print(f"=== {title} ===")
    for i, v in enumerate(m, start=1):
        print(f"step{i:2d}  {v:.2f}")
    print(f"12步平均 MAPE: {avg12:.2f}")
    return avg12


def vrange(starts, stops):
    """Create ranges of integers for multiple start/stop

    Parameters:
        starts (1-D array_like): starts for each range
        stops (1-D array_like): stops for each range (same shape as starts)
        
        Lengths of each range should be equal.

    Returns:
        numpy.ndarray: 2d array for each range
        
    For example:

        >>> starts = [1, 2, 3, 4]
        >>> stops  = [4, 5, 6, 7]
        >>> vrange(starts, stops)
        array([[1, 2, 3],
               [2, 3, 4],
               [3, 4, 5],
               [4, 5, 6]])

    Ref: https://codereview.stackexchange.com/questions/83018/vectorized-numpy-version-of-arange-with-multiple-start-stop
    """
    stops = np.asarray(stops)
    l = stops - starts  # Lengths of each range. Should be equal, e.g. [12, 12, 12, ...]
    assert l.min() == l.max(), "Lengths of each range should be equal."
    indices = np.repeat(stops - l.cumsum(), l) + np.arange(l.sum())
    return indices.reshape(-1, l[0])

def print_log(*values, log=None, end="\n"):
    print(*values, end=end)
    if log:
        if isinstance(log, str):
            log = open(log, "a")
        print(*values, file=log, end=end)
        log.flush()
