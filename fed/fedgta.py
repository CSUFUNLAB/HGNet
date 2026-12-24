import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from copy import deepcopy
from hgnet import PredNet
from hgnet import process_simulation_data
from process_hypergraph_data import parse_xml_data


def create_subgraphs(X_list, edge_index_list, edge_attr_list, labels_list, num_subgraphs):
    num_graphs = len(X_list)  # 应该是1000
    num_ap = 10
    num_sta = 100
    total_nodes_per_graph = num_ap + num_sta
    ap_per_subgraph = num_ap // num_subgraphs
    sta_per_subgraph = num_sta // num_subgraphs

    all_subgraphs = []

    for graph_idx in range(num_graphs):
        X = X_list[graph_idx]
        edge_index = edge_index_list[graph_idx]
        edge_attr = edge_attr_list[graph_idx]
        labels = labels_list[graph_idx]

        graph_subgraphs = []

        for i in range(num_subgraphs):
            # 为每个子图选择AP和STA节点
            ap_start = i * ap_per_subgraph
            ap_end = (i + 1) * ap_per_subgraph if i < num_subgraphs - 1 else num_ap
            sta_start = num_ap + i * sta_per_subgraph
            sta_end = num_ap + (i + 1) * sta_per_subgraph if i < num_subgraphs - 1 else total_nodes_per_graph
            
            subgraph_nodes = set(range(ap_start, ap_end)) | set(range(sta_start, sta_end))
            
            # 初始化子图边和边属性
            subgraph_edges = []
            subgraph_edge_attr = []

            # 遍历所有边
            for i, edge in enumerate(edge_index):
                # 找出边中在子图中的节点
                nodes_in_subgraph = [node for node in edge if node in subgraph_nodes]
                
                # 如果边的所有节点都在子图中
                if len(nodes_in_subgraph) == len(edge):
                    # 原封不动地添加这条边
                    subgraph_edges.append(edge)
                    subgraph_edge_attr.append(edge_attr[i])
                # 如果边的最后两个节点在子图中
                elif edge[-2] in subgraph_nodes and edge[-1] in subgraph_nodes:
                    # 将最后两个节点组成一条新边
                    new_edge = edge[-2:]
                    subgraph_edges.append(new_edge)
                    subgraph_edge_attr.append(edge_attr[i])
                
                # 将边上的所有在子图中的节点添加到子图节点集合
                subgraph_nodes.update(nodes_in_subgraph)
            
            # 合并重复的边
            merged_edges = []
            merged_edge_attr = []
            edge_dict = {}

            for k, edge in enumerate(subgraph_edges):
                edge_key = tuple(sorted(edge))
                if edge_key in edge_dict:
                    idx = edge_dict[edge_key]
                    merged_edge_attr[idx][0] = 3  # 将第一列设为3
                    # 合并其他列，选择非零值
                    for m in range(1, len(subgraph_edge_attr[k])):
                        if subgraph_edge_attr[k][m] != 0:
                            merged_edge_attr[idx][m] = subgraph_edge_attr[k][m]
                else:
                    edge_dict[edge_key] = len(merged_edges)
                    merged_edges.append(list(edge))
                    merged_edge_attr.append(subgraph_edge_attr[k])  # 直接使用原始特征

            subgraph_edges = merged_edges
            subgraph_edge_attr = merged_edge_attr

            # 重新映射节点索引
            node_list = sorted(list(subgraph_nodes))
            old_to_new = {node: idx for idx, node in enumerate(node_list)}
            
            # 更新边的索引
            subgraph_edges = [[old_to_new[node] for node in edge] for edge in subgraph_edges]

            # 转换为PyTorch张量
            node_tensor = torch.tensor(node_list, dtype=torch.long)
            subgraph_X = X[node_tensor]
            # 保持 subgraph_edge_index 为列表形式
            subgraph_edge_index = subgraph_edges

            subgraph_edge_attr = torch.stack(subgraph_edge_attr) if subgraph_edge_attr else torch.empty(0)
            subgraph_labels = labels[node_tensor]

            graph_subgraphs.append((subgraph_X, subgraph_edge_index, subgraph_edge_attr, subgraph_labels))

        all_subgraphs.append(graph_subgraphs)

    return all_subgraphs

# 计算局部平滑置信度（基于熵）
def compute_local_smoothing_confidence(out, labels, X, K=5):
    """
    计算局部平滑置信度
    out: 模型输出
    labels: 标签
    X: 特征矩阵
    K: 非参数标签传播的传播步数（这里默认为5）
    """
    # 计算软标签
    probs = F.softmax(out, dim=0)
    
    # 计算每个节点的熵
    entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=1)
    
    # 返回每个节点的平滑置信度
    return entropy.mean().item()


# 计算邻居特征的混合矩
def compute_mixed_moments_of_neighbors(X, edge_index, edge_attr, K=5):
    """
    计算邻居特征的混合矩
    X: 特征矩阵
    edge_index: 边的索引
    edge_attr: 边的属性
    K: 混合矩的阶数（默认为5）
    """
    moments = torch.zeros(K, X.size(1)).to(X.device)  # K阶混合矩，每阶的特征维度为X.size(1)
    
    # 计算邻居节点的特征
    for k in range(K):
        # 计算k阶混合矩，假设计算k阶特征的均值
        moments[k] = torch.mean(X, dim=0)  # 这里简化为均值，可以根据需要调整为加权计算
        
    return moments


# 客户端类
class SubgraphClient:
    def __init__(self, client_id, subgraph_data, device):
        self.client_id = client_id
        self.X, self.edge_index, self.edge_attr, self.labels = subgraph_data
        self.device = device
        self.net = PredNet(8, 7, 128).to(device)  # 模型移到GPU
        self.optimizer = optim.Adam(self.net.parameters(), lr=0.001, weight_decay=1e-5)

    def train(self, global_model, epochs):
        self.net.load_state_dict(global_model.state_dict())
        self.net.train()
        
        # 将数据移到GPU
        X = self.X.to(self.device)
        edge_attr = self.edge_attr.to(self.device)
        labels = self.labels.to(self.device)
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            out = self.net([X], [self.edge_index], [edge_attr])
            out = out.squeeze(0)
        
            valid_mask = (X[:, 0] == 1) & (labels > 0)
            pred_valid = out[valid_mask].view(-1)
            true_valid = labels[valid_mask]

            loss = F.mse_loss(pred_valid, true_valid, reduction='mean')
            loss.backward()
            self.optimizer.step()

        # 计算局部平滑置信度和邻居特征的混合矩
        smoothing_confidence = compute_local_smoothing_confidence(out, labels, X)
        mixed_moments = compute_mixed_moments_of_neighbors(X, self.edge_index, edge_attr)

        return loss.item(), self.net.state_dict(), smoothing_confidence, mixed_moments


# 服务器类
class FederatedServer:
    def __init__(self, global_model):
        self.global_model = global_model

    def aggregate(self, client_models, client_metrics):
        aggregated_model = deepcopy(self.global_model)
        aggregated_dict = aggregated_model.state_dict()

        # 客户端上传的权重、平滑置信度、混合矩
        for key in aggregated_dict.keys():
            # 计算加权平均
            weights = [client_model[key].float() for client_model in client_models]
            confidences = [metric[0] for metric in client_metrics]  # 局部平滑置信度
            mixed_moments = [metric[1] for metric in client_metrics]  # 混合矩特征

            # 根据平滑置信度加权
            weighted_weights = [w * c for w, c in zip(weights, confidences)]
            aggregated_dict[key] = torch.stack(weighted_weights, 0).mean(0)

        aggregated_model.load_state_dict(aggregated_dict)
        return aggregated_model

    def update_global_model(self, new_model):
        self.global_model = new_model


# 计算在完整图上的损失
def evaluate_on_full_graph(model, X, edge_index, edge_attr, labels, device):
    model.eval()
    with torch.no_grad():
        X = [x.to(device) for x in X]
        edge_attr = [e.to(device) for e in edge_attr]
        labels = [l.to(device) for l in labels]

        total_loss = 0
        total_samples = 0

        for i in range(len(X)):
            out = model([X[i]], [edge_index[i]], [edge_attr[i]])
            out = out.squeeze(0)

            valid_mask = (X[i][:, 0] == 1) & (labels[i] > 0)
            pred_valid = out[valid_mask].view(-1)
            true_valid = labels[i][valid_mask]

            loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
            total_loss += loss.item()
            total_samples += pred_valid.size(0)

        avg_loss = total_loss / total_samples
        return avg_loss


# 联邦训练过程
def federated_subgraph_training(clients, server, num_rounds, local_epochs, val_data, device, patience=20):
    best_val_loss = float('inf')
    best_model = None
    rounds_without_improvement = 0

    with open('/home/mls/pred2/lusa3.txt', 'w') as f:
        for round in range(num_rounds):
            client_models = []
            client_metrics = []  # 收集客户端的指标（平滑置信度和混合矩）
            total_loss = 0
            for client in clients:
                loss, model, smoothing_confidence, mixed_moments = client.train(server.global_model, local_epochs)
                client_models.append(model)
                client_metrics.append((smoothing_confidence, mixed_moments))  # 将客户端指标添加到metrics
                total_loss += loss
            
            avg_loss = total_loss / len(clients)
            print(f"轮次 {round + 1}, 平均训练损失: {avg_loss:.5f}")
            f.write(f"轮次 {round + 1}, 平均训练损失: {avg_loss:.5f}\n")
            f.flush()

            server.global_model = server.aggregate(client_models, client_metrics)  # 传递metrics到聚合函数

            val_loss = evaluate_on_full_graph(server.global_model, *val_data, device)
            print(f"轮次 {round + 1}, 验证损失: {val_loss:.5f}")
            f.write(f"轮次 {round + 1}, 验证损失: {val_loss:.5f}\n")
            f.flush()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model = deepcopy(server.global_model)
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1

            if rounds_without_improvement >= patience:
                print(f"在第 {round + 1} 轮提前停止")
                f.write(f"在第 {round + 1} 轮提前停止\n")
                f.flush()
                break

    return best_model if best_model is not None else server.global_model


# 主程序
if __name__ == "__main__":
    device = torch.device("cuda:0")
    simulations = parse_xml_data("/home/mls/pred2/possion.xml")
    X, labels, edge_index, edge_attr = process_simulation_data(simulations)

    num_graphs = len(X)
    train_size = int(0.6 * num_graphs)
    val_size = int(0.2 * num_graphs)
    
    train_indices = range(train_size)
    val_indices = range(train_size, train_size + val_size)
    test_indices = range(train_size + val_size, num_graphs)

    train_data = ([X[i] for i in train_indices], [edge_index[i] for i in train_indices], 
                  [edge_attr[i] for i in train_indices], [labels[i] for i in train_indices])
    val_data = ([X[i] for i in val_indices], [edge_index[i] for i in val_indices], 
                [edge_attr[i] for i in val_indices], [labels[i] for i in val_indices])
    test_data = ([X[i] for i in test_indices], [edge_index[i] for i in test_indices], 
                 [edge_attr[i] for i in test_indices], [labels[i] for i in test_indices])

    num_subgraphs = 2
    all_subgraphs = create_subgraphs(*train_data, num_subgraphs)
    
    clients = []
    for graph_idx, graph_subgraphs in enumerate(all_subgraphs):
        for subgraph_idx, subgraph_data in enumerate(graph_subgraphs):
            client_id = f"graph_{graph_idx}_subgraph_{subgraph_idx}"
            clients.append(SubgraphClient(client_id, subgraph_data, device))
    global_model = PredNet(8, 7, 128).to(device)
    server = FederatedServer(global_model)

    num_rounds = 60
    local_epochs = 3
    final_model = federated_subgraph_training(clients, server, num_rounds, local_epochs, val_data, device)

    print("基于子图的联邦学习训练完成！")

    test_loss = evaluate_on_full_graph(final_model, *test_data, device)
    print(f"测试集损失: {test_loss:.5f}")

    with open('lusa3.txt', 'a') as f:
        f.write(f"最终测试损失: {test_loss:.5f}\n")
        f.flush()
