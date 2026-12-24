import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from copy import deepcopy
from hgnet import PredNet
from hgnet import process_simulation_data
from process_hypergraph_data import parse_xml_data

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
            out = out.squeeze(0)  # 移除批次维度

            valid_mask = (X[i][:, 0] == 1) & (labels[i] > 0)
            pred_valid = out[valid_mask].view(-1)
            true_valid = labels[i][valid_mask]

            loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
            total_loss += loss.item()
            total_samples += pred_valid.size(0)

        avg_loss = total_loss / total_samples
        return avg_loss

def create_subgraphs(X_list, edge_index_list, edge_attr_list, labels_list, num_subgraphs):
    num_graphs = len(X_list)  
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
                    merged_edge_attr.append(subgraph_edge_attr[k])  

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

class FederatedServer:
    def __init__(self, global_model):
        self.global_model = global_model
        self.global_node_structure = None
        self.global_edge_structure = None

    def compute_structure_similarity(self, client_node_structures, client_edge_structures):
        if self.global_node_structure is None:
            self.global_node_structure = torch.mean(torch.stack(client_node_structures), dim=0)
        if self.global_edge_structure is None:
            self.global_edge_structure = torch.mean(torch.stack(client_edge_structures), dim=0)
        
        similarities = []
        for node_structure, edge_structure in zip(client_node_structures, client_edge_structures):
            node_sim = F.cosine_similarity(self.global_node_structure.unsqueeze(0), node_structure.unsqueeze(0))
            edge_sim = F.cosine_similarity(self.global_edge_structure.unsqueeze(0), edge_structure.unsqueeze(0))
            sim = (node_sim + edge_sim) / 2  # 取节点和边相似度的平均
            similarities.append(sim.item())
        
        return similarities

    def aggregate(self, client_models, client_node_structures, client_edge_structures):
        similarities = self.compute_structure_similarity(client_node_structures, client_edge_structures)
        weights = torch.softmax(torch.tensor(similarities), dim=0)

        aggregated_model = deepcopy(self.global_model)
        aggregated_dict = aggregated_model.state_dict()

        for key in aggregated_dict.keys():
            weighted_params = torch.stack([weights[i] * client_model[key].float() 
                                           for i, client_model in enumerate(client_models)], 0)
            aggregated_dict[key] = torch.sum(weighted_params, dim=0)

        aggregated_model.load_state_dict(aggregated_dict)
        return aggregated_model

    def update_global_model(self, new_model):
        self.global_model = new_model

class SubgraphClient:
    def __init__(self, client_id, subgraph_data):
        self.client_id = client_id
        self.X, self.edge_index, self.edge_attr, self.labels = subgraph_data
        self.net = PredNet(8, 7, 128)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=0.001, weight_decay=1e-5)

    def train(self, global_model, epochs):
        self.net.load_state_dict(global_model.state_dict())
        self.net.train()
        
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            out = self.net([self.X], [self.edge_index], [self.edge_attr])
            out = out.squeeze(0)
        
            valid_mask = (self.X[:, 0] == 1) & (self.labels > 0)
            pred_valid = out[valid_mask].view(-1)
            true_valid = self.labels[valid_mask]

            loss = F.mse_loss(pred_valid, true_valid, reduction='mean')
            loss.backward()
            self.optimizer.step()

        # 获取经过EdgeModel和NodeModel处理后的特征
        with torch.no_grad():
            X = self.net.node_bn(self.X)
            X = self.net.node_linear(X)
            edge_attr = self.net.edge_bn(self.edge_attr)
            edge_attr = self.net.edge_linear(edge_attr)

            edge_attr = self.net.edge_model(X, self.edge_index, edge_attr)
            X = self.net.node_model(X, self.edge_index, edge_attr)

        # 计算平均节点特征和边特征作为子图的结构表示
        avg_node_features = torch.mean(X, dim=0)
        avg_edge_features = torch.mean(edge_attr, dim=0)

        return loss.item(), self.net.state_dict(), avg_node_features, avg_edge_features

# FederatedServer 类保持不变
def federated_subgraph_training(clients, server, num_rounds, local_epochs, val_data, device, patience=20):
    best_val_loss = float('inf')
    best_model = None
    rounds_without_improvement = 0

    for round in range(num_rounds):
        client_models = []
        client_node_structures = []
        client_edge_structures = []
        total_loss = 0
        for client in clients:
            loss, model, node_structure, edge_structure = client.train(server.global_model, local_epochs)
            client_models.append(model)
            client_node_structures.append(node_structure)
            client_edge_structures.append(edge_structure)
            total_loss += loss
        
        avg_loss = total_loss / len(clients)
        print(f"Round {round + 1}, Average Training Loss: {avg_loss:.5f}")

        server.global_model = server.aggregate(client_models, client_node_structures, client_edge_structures)

        # 在验证集上评估模型
        val_loss = evaluate_on_full_graph(server.global_model, *val_data, device)
        print(f"Round {round + 1}, Validation Loss: {val_loss:.5f}")

        # 检查是否是最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = deepcopy(server.global_model)
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1

        # 早停
        if rounds_without_improvement >= patience:
            print(f"Early stopping at round {round + 1}")
            break

    return best_model if best_model is not None else server.global_model

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    simulations = parse_xml_data("E:/data/possion.xml")
    X, labels, edge_index, edge_attr = process_simulation_data(simulations)

    # 按原顺序划分数据集
    num_graphs = len(X)
    train_size = int(0.6 * num_graphs)
    val_size = int(0.2 * num_graphs)
    
    train_indices = range(train_size)
    val_indices = range(train_size, train_size + val_size)
    test_indices = range(train_size + val_size, num_graphs)

    # 创建训练、验证和测试数据集
    train_data = ([X[i] for i in train_indices], [edge_index[i] for i in train_indices], 
                  [edge_attr[i] for i in train_indices], [labels[i] for i in train_indices])
    val_data = ([X[i] for i in val_indices], [edge_index[i] for i in val_indices], 
                [edge_attr[i] for i in val_indices], [labels[i] for i in val_indices])
    test_data = ([X[i] for i in test_indices], [edge_index[i] for i in test_indices], 
                 [edge_attr[i] for i in test_indices], [labels[i] for i in test_indices])

    # 创建子图 
    num_subgraphs = 5
    all_subgraphs = create_subgraphs(*train_data, num_subgraphs)
    
    # 创建客户端和服务器
    clients = []
    for graph_idx, graph_subgraphs in enumerate(all_subgraphs):
        for subgraph_idx, subgraph_data in enumerate(graph_subgraphs):
            client_id = f"graph_{graph_idx}_subgraph_{subgraph_idx}"
            clients.append(SubgraphClient(client_id, subgraph_data))
    global_model = PredNet(8, 7, 128).to(device)
    server = FederatedServer(global_model)

    # 开始联邦学习
    num_rounds = 60
    local_epochs = 3
    final_model = federated_subgraph_training(clients, server, num_rounds, local_epochs, val_data, device)

    print("基于子图的联邦学习训练完成！")

    # 在测试集上评估最终模型
    test_loss = evaluate_on_full_graph(final_model, *test_data, device)
    print(f"测试集损失: {test_loss:.5f}")
