import time
from copy import deepcopy
import torch
import numpy as np
from typing import Dict, List, Tuple
from process_hypergraph_data import parse_xml_data
import xgboost
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler

def process_simulation_data(simulations):
    all_X, all_labels, all_node_types = [], [], []
   
    for simulation in simulations:
        nodes = simulation['nodes']
        num_nodes = nodes.shape[0]
       
        processed_nodes = np.zeros((num_nodes, 11))  # 12 columns including flow_size and edge attributes
        for i, node in enumerate(nodes):
            id, node_type, position, channel, snr, queue, throughput = node
            x, y, z = map(float, position.split(','))
            processed_nodes[i] = [node_type, x, y, z, channel, snr, queue, 0, 0, 0, throughput]  # flow_size and edge attributes initialized as 0, throughput at the end

        # Process flow_size
        for path, size in zip(simulation['flow_paths'], simulation['flow_sizes']):
            first_sta = None
            last_sta = None
            for node in path:
                if processed_nodes[node][0] == 1:  # If it's an STA node
                    if first_sta is None:
                        first_sta = node
                    last_sta = node
            
            if first_sta is not None and last_sta is not None:
                processed_nodes[first_sta][7] += size/2   # Add half of flow_size to first STA
                processed_nodes[last_sta][7] += size/2   # Add half of flow_size to last STA

        sta_edge_index = []
        sta_edge_attr = []
        added_links = set()
        # 创建字典来存储原始的link_nodes和link_features
        link_dict = {tuple(link): features for link, features in zip(simulation['link_nodes'], simulation['link_features'])}
        
        # 处理 flow_paths 中的边
        for path in simulation['flow_paths']:

            # 处理第一个 STA-AP 边
            sta_node, ap_node = path[0], path[1]
            link = tuple(sorted([sta_node, ap_node]))
            if link not in added_links:
                if link in link_dict:
                    sta_edge_index.append(list(link))
                    sta_edge_attr.append(link_dict[link])
                    added_links.add(link)

            # 处理第二个 STA-AP 边
            ap_node, sta_node = path[2], path[3]
            link = tuple(sorted([ap_node, sta_node]))
            if link not in added_links:
                if link in link_dict:
                    sta_edge_index.append(list(link))
                    sta_edge_attr.append(link_dict[link])
                    added_links.add(link)
        
        # 将sta_edge_attr添加到对应的STA节点特征中
        for edge, attr in zip(sta_edge_index, sta_edge_attr):
            sta_node = edge[0] if processed_nodes[edge[0]][0] == 1 else edge[1]
            processed_nodes[sta_node][8] += attr[1]
            processed_nodes[sta_node][9] += attr[3]
       
        sta_edge_index = []
        sta_edge_attr = []
        added_links = set()

        # 创建字典来存储原始的link_nodes和link_features
        link_dict = {tuple(link): features for link, features in zip(simulation['link_nodes'], simulation['link_features'])}
        # 处理 flow_paths 中的边
        for path in simulation['flow_paths']:
            # 处理第一个 STA-AP 边
            sta_node, ap_node = path[0], path[1]
            link = tuple(sorted([sta_node, ap_node]))
            if link not in added_links:
                if link in link_dict:
                    sta_edge_index.append(list(link))
                    sta_edge_attr.append(link_dict[link])
                    added_links.add(link)
   
            # 处理第二个 STA-AP 边
            ap_node, sta_node = path[2], path[3]
            link = tuple(sorted([ap_node, sta_node]))
            if link not in added_links:
                if link in link_dict:
                    sta_edge_index.append(list(link))
                    sta_edge_attr.append(link_dict[link])
                    added_links.add(link)
       
        X = processed_nodes[:, :-1]  # Include all features except throughput
        labels = processed_nodes[:, -1]  # throughput is the last column
        node_types = processed_nodes[:, 0]
       
        all_X.append(X)
        all_labels.append(labels)
        all_node_types.append(node_types)

    return np.vstack(all_X), np.concatenate(all_labels), np.concatenate(all_node_types)

def train(model, X, y):
    model.fit(X, y)
    return model

def infer(model, X, y):
    predictions = model.predict(X)
    mse = mean_squared_error(y, predictions)
    return mse

if __name__ == "__main__":
    simulations = parse_xml_data("E:/data/onoff_1.xml")
    if not simulations:
        print("Failed to parse XML data. Exiting.")
        exit()

    X, y, node_types = process_simulation_data(simulations)

    # 创建STA节点掩码
    sta_mask = (node_types == 1) & (y > 0)

    # 分割数据集
    total_samples = X.shape[0]
    train_size = int(0.6 * total_samples)
    val_size = int(0.2 * total_samples)
   
    train_X = X[:train_size]
    train_y = y[:train_size]
    train_mask = sta_mask[:train_size]
   
    val_X = X[train_size:train_size+val_size]
    val_y = y[train_size:train_size+val_size]
    val_mask = sta_mask[train_size:train_size+val_size]
   
    test_X = X[train_size+val_size:]
    test_y = y[train_size+val_size:]
    test_mask = sta_mask[train_size+val_size:]

    # 筛选STA节点
    train_X_sta = train_X[train_mask]
    train_y_sta = train_y[train_mask]
    val_X_sta = val_X[val_mask]
    val_y_sta = val_y[val_mask]
    test_X_sta = test_X[test_mask]
    test_y_sta = test_y[test_mask]

    # 初始化并拟合MinMaxScaler
    scaler = MinMaxScaler(feature_range=(-1, 1))
    train_X_sta_scaled = scaler.fit_transform(train_X_sta)
    val_X_sta_scaled = scaler.transform(val_X_sta)
    test_X_sta_scaled = scaler.transform(test_X_sta)

    # 初始化XGBoost模型
    model = xgboost.XGBRegressor(max_depth=4, n_estimators=100)

    # 训练模型
    model = train(model, train_X_sta_scaled, train_y_sta)

    # 评估模型
    train_mse = infer(model, train_X_sta_scaled, train_y_sta)
    val_mse = infer(model, val_X_sta_scaled, val_y_sta)
    test_mse = infer(model, test_X_sta_scaled, test_y_sta)

    print(f"训练集MSE: {train_mse:.5f}")
    print(f"验证集MSE: {val_mse:.5f}")
    print(f"测试集MSE: {test_mse:.5f}")