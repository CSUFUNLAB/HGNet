import time
from copy import deepcopy
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

from typing import Dict, List, Tuple
from process_hypergraph_data import parse_xml_data
from torch_geometric.nn import GCNConv
from torch_geometric.nn import GATConv
from torch.optim.lr_scheduler import ReduceLROnPlateau

def process_simulation_data(simulations):
    all_X, all_labels, all_edge_index = [], [], []
    
    for simulation in simulations:
        nodes = simulation['nodes']
        num_nodes = nodes.shape[0]
        
        processed_nodes = np.zeros((num_nodes, 11))  # 10 columns including flow_size
        for i, node in enumerate(nodes):
            id, node_type, position, channel, snr, queue,throughput = node
            x, y, z = map(float, position.split(','))
            processed_nodes[i] = [node_type, x, y, z, channel, snr, queue, 0, 0, 0, throughput]  # flow_size initialized as 0, throughput at the end
        
        edge_index = []
        sta_edge_index = []
        sta_edge_attr = []
        added_links = set()
        # 创建字典来存储原始的link_nodes和link_features
        link_dict = {tuple(link): features for link, features in zip(simulation['link_nodes'], simulation['link_features'])}
        
        # 处理 flow_paths 中的边
        for path in simulation['flow_paths']:

            # 处理第一个 STA-AP 边
            sta_node, ap_node = path[0], path[1]
            edge_index.append([sta_node, ap_node])
            link = tuple(sorted([sta_node, ap_node]))
            if link not in added_links:
                if link in link_dict:
                    sta_edge_index.append(list(link))
                    sta_edge_attr.append(link_dict[link])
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

        X = torch.FloatTensor(processed_nodes[:, :-1])  # Include all features except throughput
        labels = torch.FloatTensor(processed_nodes[:, -1])  # throughput is the last column
        node_types = processed_nodes[:, 0]
        
        all_X.append(X)
        all_labels.append(labels)
        all_edge_index.append(edge_index)

    return all_X, all_labels, all_edge_index, node_types

class PredNet(torch.nn.Module):
    def __init__(self, in_channels, hidden_channel, out_channels,dropout=0.2):
        super().__init__()
        self.node_bn = torch.nn.BatchNorm1d(in_channels)
        self.conv1 = GCNConv(in_channels, hidden_channel)
        self.conv2 = GCNConv(hidden_channel, out_channels)
        self.dropout = torch.nn.Dropout(dropout)
        self.fc = torch.nn.Linear(out_channels, 1)
        self.softplus = torch.nn.Softplus()

    def forward(self, X_seq, edge_index_seq):
        outputs = []
        for X, edge_index in zip(X_seq, edge_index_seq):
            X = self.node_bn(X)
            x = F.relu(self.conv1(X, edge_index))
            x = self.conv2(x, edge_index)
            outputs.append(x)
        
        x = torch.stack(outputs)
        x = self.fc(x)
        return self.softplus(x)

def train(net, X_seq, A_seq, lbls_seq, optimizer, batch_size=32):
    net.train()
    total_loss = 0
    total_valid_nodes = 0
   
    for i in range(0, len(X_seq), batch_size):
        optimizer.zero_grad()
        batch_X = X_seq[i:i+batch_size]
        batch_A = A_seq[i:i+batch_size]
        batch_lbls = lbls_seq[i:i+batch_size]
       
        out = net(batch_X, batch_A)
        
        # 创建有效节点掩码：node_type=1 且 throughput>0
        valid_mask = torch.stack([(x[:, 0] == 1) & (lbl > 0) for x, lbl in zip(batch_X, batch_lbls)])
        
        pred_valid = out[valid_mask]
        true_valid = torch.stack(batch_lbls)[valid_mask]
        pred_valid = out[valid_mask].view(-1)
        
        loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_valid_nodes += valid_mask.sum().item()
    
    avg_loss = total_loss / total_valid_nodes if total_valid_nodes > 0 else 0
    return avg_loss


@torch.no_grad()
def infer(net, X_seq, A_seq, lbls_seq, batch_size=32):
    net.eval()
    total_loss = 0
    total_valid_nodes = 0
    all_pred_valid = []
    all_true_valid = []
   
    for i in range(0, len(X_seq), batch_size):
        batch_X = X_seq[i:i+batch_size]
        batch_A = A_seq[i:i+batch_size]
        batch_lbls = lbls_seq[i:i+batch_size]
       
        out = net(batch_X, batch_A)
        
        # 创建有效节点掩码：node_type=1 且 throughput>0
        valid_mask = torch.stack([(x[:, 0] == 1) & (lbl > 0) for x, lbl in zip(batch_X, batch_lbls)])
        
        pred_valid = out[valid_mask]
        true_valid = torch.stack(batch_lbls)[valid_mask]
        pred_valid = out[valid_mask].view(-1)
        
        loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
        
        total_loss += loss.item()
        total_valid_nodes += valid_mask.sum().item()
    
    avg_loss = total_loss / total_valid_nodes if total_valid_nodes > 0 else 0
    return avg_loss

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    simulations = parse_xml_data("E:/data/onoff_1.xml")
    batch_size = 16
    if not simulations:
        print("Failed to parse XML data. Exiting.")
        exit()

    all_X, all_labels, all_link_nodes, node_types = process_simulation_data(simulations)

    # Split dataset
    total_timesteps = len(all_X)
    train_size = int(0.6 * total_timesteps)
    val_size = int(0.2 * total_timesteps)
    
    train_X = all_X[:train_size]
    train_labels = all_labels[:train_size]
    train_link_nodes = all_link_nodes[:train_size]
    
    val_X = all_X[train_size:train_size+val_size]
    val_labels = all_labels[train_size:train_size+val_size]
    val_link_nodes = all_link_nodes[train_size:train_size+val_size]
    
    test_X = all_X[train_size+val_size:]
    test_labels = all_labels[train_size+val_size:]
    test_link_nodes = all_link_nodes[train_size+val_size:]

    # Create edge_index sequence
    def create_edge_index_seq(link_nodes_seq):
        edge_index_seq = []
        for link_nodes in link_nodes_seq:
            edges = torch.tensor(link_nodes, dtype=torch.long).t().contiguous()
            edge_index_seq.append(edges)
        return edge_index_seq
    
    train_edge_index = create_edge_index_seq(train_link_nodes)
    val_edge_index = create_edge_index_seq(val_link_nodes)
    test_edge_index = create_edge_index_seq(test_link_nodes)

    net = PredNet(10, 128, 128)
    optimizer = optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-5)

    train_X = [X.to(device) for X in train_X]
    train_edge_index = [edge_index.to(device) for edge_index in train_edge_index]
    train_labels = [lbl.to(device) for lbl in train_labels]
    
    val_X = [X.to(device) for X in val_X]
    val_edge_index = [edge_index.to(device) for edge_index in val_edge_index]
    val_labels = [lbl.to(device) for lbl in val_labels]
    
    test_X = [X.to(device) for X in test_X]
    test_edge_index = [edge_index.to(device) for edge_index in test_edge_index]
    test_labels = [lbl.to(device) for lbl in test_labels]
    
    net = net.to(device)

    best_state = None
    best_epoch, best_val = 0, float('inf')
    for epoch in range(30):
       train_loss = train(net, train_X, train_edge_index, train_labels, optimizer, batch_size)
       val_loss = infer(net, val_X, val_edge_index, val_labels, batch_size)
       current_lr = optimizer.param_groups[0]['lr']
       print(f"Epoch: {epoch}, Train Loss: {train_loss:.5f}, Val Loss: {val_loss:.5f}, LR: {current_lr:.6f}")
    
       if val_loss < best_val:
          print(f"Update best: {val_loss:.5f}")
          best_epoch, best_val = epoch, val_loss
          best_state = deepcopy(net.state_dict())

    print(f"\nTraining finished! Best val: {best_val:.5f}")
    net.load_state_dict(best_state)
    test_loss = infer(net, test_X, test_edge_index, test_labels, batch_size)
    print(f"Final result: epoch: {best_epoch}, test loss: {test_loss:.5f}")