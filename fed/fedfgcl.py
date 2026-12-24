import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from copy import deepcopy
from hgnet import PredNet
from hgnet import process_simulation_data
from process_hypergraph_data import parse_xml_data

# Evaluate on full graph function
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

# Subgraph Client with FGCL (Federated Graph Contrastive Learning)
class SubgraphClient:
    def __init__(self, client_id, subgraph_data, device):
        self.client_id = client_id
        self.X, self.edge_index, self.edge_attr, self.labels = subgraph_data
        self.device = device
        self.net = PredNet(8, 7, 128).to(device)  # Model on GPU
        self.optimizer = optim.Adam(self.net.parameters(), lr=0.001, weight_decay=1e-5)

    def train(self, global_model, epochs):
        self.net.load_state_dict(global_model.state_dict())
        self.net.train()
        
        # Move data to GPU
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

            # Standard training loss (MSE)
            total_loss = F.mse_loss(pred_valid, true_valid, reduction='mean')
            total_loss.backward()
            self.optimizer.step()

        return total_loss.item(), self.net.state_dict()

# Federated Server
class FederatedServer:
    def __init__(self, global_model):
        self.global_model = global_model

    def aggregate(self, client_models):
        aggregated_model = deepcopy(self.global_model)
        aggregated_dict = aggregated_model.state_dict()

        for key in aggregated_dict.keys():
            aggregated_dict[key] = torch.stack([client_model[key].float() for client_model in client_models], 0).mean(0)

        aggregated_model.load_state_dict(aggregated_dict)
        return aggregated_model

    def update_global_model(self, new_model):
        self.global_model = new_model

# Federated subgraph training with FGCL
def federated_subgraph_training(clients, server, num_rounds, local_epochs, val_data, device, patience=20):
    best_val_loss = float('inf')
    best_model = None
    rounds_without_improvement = 0

    with open('/home/mls/prediction_1/lusa1.txt', 'w') as f:
        for round in range(num_rounds):
            client_models = []
            total_loss = 0
            for client in clients:
                loss, model = client.train(server.global_model, local_epochs)
                client_models.append(model)
                total_loss += loss
            
            avg_loss = total_loss / len(clients)
            print(f"轮次 {round + 1}, 平均训练损失: {avg_loss:.5f}")
            f.write(f"轮次 {round + 1}, 平均训练损失: {avg_loss:.5f}\n")
            f.flush()

            server.global_model = server.aggregate(client_models)

            # Perform FGCL (Contrastive Learning) after each round of federated training
            fgcl_loss = fgcl_loss_fn(server.global_model, *val_data, device)
            print(f"轮次 {round + 1}, FGCL损失: {fgcl_loss:.5f}")
            f.write(f"轮次 {round + 1}, FGCL损失: {fgcl_loss:.5f}\n")
            f.flush()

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

# FGCL loss (Contrastive Learning Loss)
def fgcl_loss_fn(model, X, edge_index, edge_attr, labels, device):
    model.eval()
    with torch.no_grad():
        X = [x.to(device) for x in X]
        edge_attr = [e.to(device) for e in edge_attr]
        labels = [l.to(device) for l in labels]
        
        total_loss = 0

        # Loop over each graph (X, edge_index, edge_attr)
        for i in range(len(X)):
            out = model([X[i]], [edge_index[i]], [edge_attr[i]])
            out = out.squeeze(0)

            valid_mask = (X[i][:, 0] == 1) & (labels[i] > 0)
            pred_valid = out[valid_mask].view(-1)
            true_valid = labels[i][valid_mask]

            # Only consider edges of length 2
            positive_pairs = []
            negative_pairs = []

            # Find all edges of length 2 for contrastive loss
            for idx, edge in enumerate(edge_index[i]):
                if len(edge) == 2:  # Length 2 edges
                    nodes_in_subgraph = [node for node in edge if node in set(range(len(pred_valid)))]  # If nodes are valid
                    if len(nodes_in_subgraph) == len(edge):  # If both nodes are in the subgraph
                        positive_pairs.append(torch.exp(-torch.abs(pred_valid[edge[0]] - true_valid[edge[0]])))
                        negative_pairs.append(torch.exp(torch.abs(pred_valid[edge[0]] - true_valid[edge[0]])))

            positive_pairs = torch.stack(positive_pairs) if positive_pairs else torch.tensor([0.0]).to(device)
            negative_pairs = torch.stack(negative_pairs) if negative_pairs else torch.tensor([0.0]).to(device)

            loss = torch.mean(positive_pairs - negative_pairs)
            total_loss += loss.item()

    return total_loss

# Function to create subgraphs (no change)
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
            ap_start = i * ap_per_subgraph
            ap_end = (i + 1) * ap_per_subgraph if i < num_subgraphs - 1 else num_ap
            sta_start = num_ap + i * sta_per_subgraph
            sta_end = num_ap + (i + 1) * sta_per_subgraph if i < num_subgraphs - 1 else total_nodes_per_graph
            
            subgraph_nodes = set(range(ap_start, ap_end)) | set(range(sta_start, sta_end))
            
            # Initialize subgraph edges and attributes
            subgraph_edges = []
            subgraph_edge_attr = []

            # Iterate over edges and include all edges
            for i, edge in enumerate(edge_index):
                nodes_in_subgraph = [node for node in edge if node in subgraph_nodes]
                if len(nodes_in_subgraph) == len(edge):
                    subgraph_edges.append(edge)
                    subgraph_edge_attr.append(edge_attr[i])

            # Combine duplicate edges
            merged_edges = []
            merged_edge_attr = []
            edge_dict = {}

            for k, edge in enumerate(subgraph_edges):
                edge_key = tuple(sorted(edge))
                if edge_key in edge_dict:
                    idx = edge_dict[edge_key]
                    merged_edge_attr[idx][0] = 3  # Set the first column to 3
                    for m in range(1, len(subgraph_edge_attr[k])):
                        if subgraph_edge_attr[k][m] != 0:
                            merged_edge_attr[idx][m] = subgraph_edge_attr[k][m]
                else:
                    edge_dict[edge_key] = len(merged_edges)
                    merged_edges.append(list(edge))
                    merged_edge_attr.append(subgraph_edge_attr[k])

            subgraph_edges = merged_edges
            subgraph_edge_attr = merged_edge_attr

            # Reindex node labels
            node_list = sorted(list(subgraph_nodes))
            old_to_new = {node: idx for idx, node in enumerate(node_list)}

            subgraph_edges = [[old_to_new[node] for node in edge] for edge in subgraph_edges]

            # Convert to PyTorch tensors
            node_tensor = torch.tensor(node_list, dtype=torch.long)
            subgraph_X = X[node_tensor]
            subgraph_edge_index = subgraph_edges

            subgraph_edge_attr = torch.stack(subgraph_edge_attr) if subgraph_edge_attr else torch.empty(0)
            subgraph_labels = labels[node_tensor]

            graph_subgraphs.append((subgraph_X, subgraph_edge_index, subgraph_edge_attr, subgraph_labels))

        all_subgraphs.append(graph_subgraphs)

    return all_subgraphs

if __name__ == "__main__":
    device = torch.device("cuda:3")
    simulations = parse_xml_data("/home/mls/prediction_1/possion.xml")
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

    num_subgraphs = 5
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

    with open('lusa1.txt', 'a') as f:
        f.write(f"最终测试损失: {test_loss:.5f}\n")
        f.flush()
