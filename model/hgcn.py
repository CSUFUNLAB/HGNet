import time
from copy import deepcopy
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

from dhg import Hypergraph
from typing import Dict, List, Tuple
from dhg.models import HGNNP
from dhg.nn import HGNNPConv
from dhg.nn import HNHNConv
from dhg.nn import HyperGCNConv
from dhg.nn import UniGCNConv, UniGATConv, UniSAGEConv, UniGINConv, MultiHeadWrapper

from dhg.random import set_seed
from process_hypergraph_data_20250308 import parse_xml_data
from dhg.structure.hypergraphs import Hypergraph

def process_simulation_data(simulations):
    all_X, all_labels, all_networks, all_flow_paths, all_link_nodes = [], [], [], [], []
    
    for simulation in simulations:
        nodes = simulation['nodes']
        num_nodes = nodes.shape[0]
        
        processed_nodes = np.zeros((num_nodes, 11))  # 10 columns including flow_size
        for i, node in enumerate(nodes):
            id, node_type, position, channel, snr, queue, throughput = node
            x, y, z = map(float, position.split(','))
            processed_nodes[i] = [node_type, x, y, z, channel, snr, queue, 0, 0, 0, throughput]  # flow_size initialized as 0, throughput at the end
        
        # 创建字典来存储原始的link_nodes和link_features
        link_dict = {tuple(link): features for link, features in zip(simulation['link_nodes'], simulation['link_features'])}
        
        # 处理 flow_paths 中的边
        edge_index = []
        sta_edge_index = []
        sta_edge_attr = []
        link_distances = []  # 新增：用于存储link_distances
        added_links = set()
        
        # Process flow_size
        for path, size in zip(simulation['flow_paths'], simulation['flow_sizes']):
            last_sta = None
            for node in reversed(path):
                if processed_nodes[node][0] == 1:  # If it's an STA node
                    last_sta = node
                    break
            if last_sta is not None:
                processed_nodes[last_sta][7] += size  # Add flow_size

        for path in simulation['flow_paths']:
            # 处理第一个 STA-AP 边
            sta_node, ap_node = path[0], path[1]
            edge_index.append([sta_node, ap_node])
            link = tuple(sorted([sta_node, ap_node]))
            if link not in added_links:
                if link in link_dict:
                    sta_edge_index.append(list(link))
                    sta_edge_attr.append(link_dict[link])
                    link_distances.append(float(link_dict[link][1]))  # 新增：提取第二列作为distance
                    added_links.add(link)

            # 处理 AP-AP 边
            ap_node1, ap_node2 = path[1], path[2]
            edge_index.append([ap_node1, ap_node2])

            # 处理第二个 STA-AP 边
            ap_node, sta_node = path[2], path[3]
            edge_index.append([sta_node, ap_node])
            link = tuple(sorted([ap_node, sta_node]))
            if link not in added_links:
                if link in link_dict:
                    sta_edge_index.append(list(link))
                    sta_edge_attr.append(link_dict[link])
                    link_distances.append(float(link_dict[link][1]))  # 新增：提取第二列作为distance
                    added_links.add(link)

        # Process flow_size
        for path, size in zip(simulation['flow_paths'], simulation['flow_sizes']):
            last_sta = None
            for node in reversed(path):
                if processed_nodes[node][0] == 1:  # If it's an STA node
                    last_sta = node
                    break
            if last_sta is not None:
                processed_nodes[last_sta][7] += size  # Add flow_size
        
        # 将sta_edge_attr添加到对应的STA节点特征中
        for edge, attr in zip(sta_edge_index, sta_edge_attr):
            sta_node = edge[0] if processed_nodes[edge[0]][0] == 1 else edge[1]
            processed_nodes[sta_node][8] += attr[1]
            processed_nodes[sta_node][9] += attr[3]
        
        X = torch.FloatTensor(processed_nodes[:, :-1])
        labels = torch.FloatTensor(processed_nodes[:, -1])
        
        all_X.append(X)
        all_labels.append(labels)
        all_networks.append(simulation['networks'])
        all_flow_paths.append(simulation['flow_paths'])
        all_link_nodes.append(sta_edge_index)

    return all_X, all_labels, all_networks, all_flow_paths, all_link_nodes

class PredNet(torch.nn.Module):
    def __init__(self, in_channels, hidden_channel, out_channels, use_bn=True, dropout_rate=0.5):
        super().__init__()
        self.node_bn = torch.nn.BatchNorm1d(in_channels)
        self.hgnnp = HGNNPConv(in_channels, hidden_channel, use_bn)
        self.node_linear = torch.nn.Linear(in_channels, hidden_channel)
        self.lstm = torch.nn.LSTM(out_channels, out_channels, num_layers=2, batch_first=True)
        self.fc = torch.nn.Linear(out_channels, 1)
        self.softplus = torch.nn.Softplus()

    def forward(self, X_seq, A_seq):
        outputs = []
        for X, A in zip(X_seq, A_seq):
            X = self.node_bn(X)
            x = self.hgnnp(X, A)
            outputs.append(x)
        
        x = torch.stack(outputs)
        x, _ = self.lstm(x)
        x = self.fc(x)
        return self.softplus(x)

def train(net, X_seq, A_seq, lbls_seq, optimizer, batch_size):
    net.train()
    total_loss = 0
    total_valid_nodes = 0
    
    for i in range(0, len(X_seq), batch_size):
        optimizer.zero_grad()
        batch_X = X_seq[i:i+batch_size]
        batch_A = A_seq[i:i+batch_size]
        batch_lbls = lbls_seq[i:i+batch_size]
        
        outs = net(batch_X, batch_A)
        # 创建有效节点掩码：node_type=1 且 throughput>0
        valid_mask = torch.stack([(x[:, 0] == 1) & (lbl > 0) for x, lbl in zip(batch_X, batch_lbls)])
        
        pred_valid = outs.view(-1)[valid_mask.view(-1)]
        true_valid = torch.cat(batch_lbls)[valid_mask.view(-1)]

        loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_valid_nodes += valid_mask.sum().item()
    
    avg_loss = total_loss / total_valid_nodes if total_valid_nodes > 0 else 0
    return avg_loss

@torch.no_grad()
def infer(net, X_seq, A_seq, lbls_seq, batch_size):
    net.eval()
    total_loss = 0
    total_valid_nodes = 0
    
    for i in range(0, len(X_seq), batch_size):
        batch_X = X_seq[i:i+batch_size]
        batch_A = A_seq[i:i+batch_size]
        batch_lbls = lbls_seq[i:i+batch_size]
       
        outs = net(batch_X, batch_A)
        
        # 创建有效节点掩码：node_type=1 且 throughput>0
        valid_mask = torch.stack([(x[:, 0] == 1) & (lbl > 0) for x, lbl in zip(batch_X, batch_lbls)])
        
        pred_valid = outs.view(-1)[valid_mask.view(-1)]
        true_valid = torch.cat(batch_lbls)[valid_mask.view(-1)]

        loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
        
        total_loss += loss.item()
        total_valid_nodes += valid_mask.sum().item()
    
    avg_loss = total_loss / total_valid_nodes if total_valid_nodes > 0 else 0
    return avg_loss

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    simulations = parse_xml_data("E:/data/onoff-100.xml")
    batch_size = 16
    if not simulations:
        print("Failed to parse XML data. Exiting.")
        exit()

    all_X, all_labels, all_networks, all_flow_paths, all_link_nodes = process_simulation_data(simulations)

    # Split dataset
    total_timesteps = len(all_X)
    train_size = int(0.6 * total_timesteps)
    val_size = int(0.2 * total_timesteps)
    
    train_X = all_X[:train_size]
    train_labels = all_labels[:train_size]
    train_networks = all_networks[:train_size]
    train_flow_paths = all_flow_paths[:train_size]
    train_link_nodes = all_link_nodes[:train_size]
    
    val_X = all_X[train_size:train_size+val_size]
    val_labels = all_labels[train_size:train_size+val_size]
    val_networks = all_networks[train_size:train_size+val_size]
    val_flow_paths = all_flow_paths[train_size:train_size+val_size]
    val_link_nodes = all_link_nodes[train_size:train_size+val_size]
    
    test_X = all_X[train_size+val_size:]
    test_labels = all_labels[train_size+val_size:]
    test_networks = all_networks[train_size+val_size:]
    test_flow_paths = all_flow_paths[train_size+val_size:]
    test_link_nodes = all_link_nodes[train_size+val_size:]

    # Create hypergraph sequence
    def create_hypergraph_seq(X_seq, networks_seq, flow_paths_seq, link_nodes_seq):
        G_seq = []
        for X, networks, flow_paths, link_nodes in zip(
            X_seq, networks_seq, flow_paths_seq, link_nodes_seq):
            num_vertices = X.shape[0]
            G = Hypergraph(num_vertices)
            G.add_hyperedges(networks, group_name="network_edge")
            G.add_hyperedges(flow_paths, group_name="flow_edge")
            G.add_hyperedges(link_nodes, group_name="link_edge")
            G_seq.append(G)
        return G_seq
    
    train_G = create_hypergraph_seq(train_X, train_networks, train_flow_paths, train_link_nodes)
    val_G = create_hypergraph_seq(val_X, val_networks, val_flow_paths, val_link_nodes)
    test_G = create_hypergraph_seq(test_X, test_networks, test_flow_paths, test_link_nodes)

    net = PredNet(10, 128, 128)  # 7 个节点特征，7 个边特征，128 隐藏特征
    optimizer = optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-5)

    train_X = [X.to(device) for X in train_X]
    train_G = [G.to(device) for G in train_G]
    train_labels = [lbl.to(device) for lbl in train_labels]
    
    val_X = [X.to(device) for X in val_X]
    val_G = [G.to(device) for G in val_G]
    val_labels = [lbl.to(device) for lbl in val_labels]
    
    test_X = [X.to(device) for X in test_X]
    test_G = [G.to(device) for G in test_G]
    test_labels = [lbl.to(device) for lbl in test_labels]
    
    net = net.to(device)

    best_state = None
    best_epoch, best_val = 0, float('inf')
    patience = 50
    no_improve = 0
    for epoch in range(100):
        train_loss = train(net, train_X, train_G, train_labels, optimizer, batch_size)
        val_loss = infer(net, val_X, val_G, val_labels, batch_size)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch: {epoch}, Train Loss: {train_loss:.5f}, Val Loss: {val_loss:.5f}, LR: {current_lr:.6f}")

        if val_loss < best_val:
            print(f"Update best: {val_loss:.5f}")
            best_epoch, best_val = epoch, val_loss
            best_state = deepcopy(net.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch}")
                break

    print(f"Train finished! Best val: {best_val:.5f}")
    print(f"\nTest started!")
    net.load_state_dict(best_state)
    test_loss = infer(net, test_X, test_G, test_labels, batch_size)
    print(f"Final result: epoch: {best_epoch}, test loss: {test_loss:.5f}")
