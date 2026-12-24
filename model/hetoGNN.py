import time
from copy import deepcopy
import torch
import torch.optim as optim
import numpy as np

from process_hypergraph_data import parse_xml_data
from torch_geometric.nn import GATConv
import torch.nn as nn
import torch.nn.functional as F


def process_simulation_data(simulations):
    all_X, all_labels, all_edge_index, all_edge_attr = [], [], [], []
    
    for simulation in simulations:
        nodes = simulation['nodes']
        num_nodes = nodes.shape[0]
       
        processed_nodes = np.zeros((num_nodes, 8))
        for i, node in enumerate(nodes):
            id, node_type, position, channel, snr, queue, throughput = node
            x, y, z = map(float, position.split(','))
            processed_nodes[i] = [node_type, x, y, z, channel, snr, queue, throughput]

        link_dict = {
            tuple(link): features
            for link, features in zip(simulation['link_nodes'], simulation['link_features'])
        }

        X = torch.FloatTensor(processed_nodes[:, :7])       # [num_nodes, 7]
        labels = torch.FloatTensor(processed_nodes[:, -1])  # [num_nodes]

        edge_src, edge_dst = [], []
        edge_attr_list = []

        # 1) flow paths，类型 0
        for path, size in zip(simulation['flow_paths'], simulation['flow_sizes']):
            attr = [0, float(size), 0, 0, 0, 0, 0]
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                edge_src += [u, v]
                edge_dst += [v, u]
                edge_attr_list += [attr, attr]  # 同一个 flow 的边共用 attr

        # 2) networks，类型 1
        for network in simulation['networks']:
            first_node = network[0]
            channel = int(processed_nodes[first_node][4])
            attr = [1, 0, float(channel), 0, 0, 0, 0]
            for i in range(len(network)):
                for j in range(i + 1, len(network)):
                    u, v = network[i], network[j]
                    edge_src += [u, v]
                    edge_dst += [v, u]
                    edge_attr_list += [attr, attr]

        # 3) links，类型 2
        for (u, v), features in link_dict.items():
            f = list(map(float, features))  # 4 维链路特征
            attr = [2, 0, 0] + f            # 一共 7 维
            edge_src += [u, v]
            edge_dst += [v, u]
            edge_attr_list += [attr, attr]

        edge_index = torch.LongTensor([edge_src, edge_dst])  # [2, E]
        edge_attr = torch.FloatTensor(edge_attr_list)        # [E, 7]

        all_X.append(X)
        all_labels.append(labels)
        all_edge_index.append(edge_index)
        all_edge_attr.append(edge_attr)

    return all_X, all_labels, all_edge_index, all_edge_attr

class RelGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, edge_dim, num_relations=3, heads=1, dropout=0.0):
        super(RelGATLayer, self).__init__()
        self.num_relations = num_relations
        self.convs = nn.ModuleList([
            GATConv(
                in_channels=in_dim,
                out_channels=out_dim // heads,
                heads=heads,
                concat=True,          # heads * (out_dim // heads) = out_dim
                edge_dim=edge_dim,    # 关键：边特征参与注意力
                dropout=dropout,
                add_self_loops=True
            )
            for _ in range(num_relations)
        ])

    def forward(self, x, edge_index, edge_attr):
        """
        x:         [N, in_dim]
        edge_index:[2, E]
        edge_attr: [E, edge_dim]，第0维是 edge_type
        """
        edge_type = edge_attr[:, 0].long()   # 0/1/2
        out = 0

        for r in range(self.num_relations):
            mask = (edge_type == r)
            if mask.sum() == 0:
                continue
            ei_r = edge_index[:, mask]       # [2, E_r]
            ea_r = edge_attr[mask]           # [E_r, edge_dim]
            out_r = self.convs[r](x, ei_r, ea_r)  # [N, out_dim]
            out = out + out_r

        return F.elu(out)

class PredNet(nn.Module):
    def __init__(self, node_features, edge_features, hidden_features,
                 num_relations=3, num_gcn_layers=2, heads=1, dropout=0.0):
        super(PredNet, self).__init__()

        self.node_bn = nn.BatchNorm1d(node_features)
        self.node_linear = nn.Linear(node_features, hidden_features)

        self.gnn_layers = nn.ModuleList()
        self.gnn_layers.append(
            RelGATLayer(
                in_dim=hidden_features,
                out_dim=hidden_features,
                edge_dim=edge_features,   # 7
                num_relations=num_relations,
                heads=heads,
                dropout=dropout
            )
        )
        for _ in range(num_gcn_layers - 1):
            self.gnn_layers.append(
                RelGATLayer(
                    in_dim=hidden_features,
                    out_dim=hidden_features,
                    edge_dim=edge_features,
                    num_relations=num_relations,
                    heads=heads,
                    dropout=dropout
                )
            )

        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(hidden_features, hidden_features, num_layers=2, batch_first=True)
        self.fc = nn.Linear(hidden_features, 1)
        self.softplus = nn.Softplus()

    def forward(self, X_seq, edge_index_seq, edge_attr_seq):
        outputs = []
        for X, edge_index, edge_attr in zip(X_seq, edge_index_seq, edge_attr_seq):
            # 节点输入层
            X = self.node_bn(X)
            X = self.node_linear(X)

            # 多层关系 GAT
            for layer in self.gnn_layers:
                X = layer(X, edge_index, edge_attr)
                X = self.dropout(X)

            outputs.append(X)   # [num_nodes, hidden]

        x = torch.stack(outputs)  # [T, num_nodes, hidden]
        x, _ = self.lstm(x)
        x = self.fc(x)            # [T, num_nodes, 1]
        return self.softplus(x)

def train(net, X_seq, edge_index_seq, edge_attr_seq, lbls_seq, optimizer, batch_size):
    net.train()
    total_loss = 0
    total_valid_nodes = 0
    
    for i in range(0, len(X_seq), batch_size):
        optimizer.zero_grad()
        batch_X = X_seq[i:i+batch_size]
        batch_edge_index = edge_index_seq[i:i+batch_size]
        batch_edge_attr = edge_attr_seq[i:i+batch_size]
        batch_lbls = lbls_seq[i:i+batch_size]
        
        out = net(batch_X, batch_edge_index, batch_edge_attr)
        
        # 创建有效节点掩码：node_type=1 且 throughput>0
        valid_mask = torch.stack([(x[:, 0] == 1) & (lbl > 0) for x, lbl in zip(batch_X, batch_lbls)])
        
        pred_valid = out[valid_mask]
        true_valid = torch.stack(batch_lbls)[valid_mask]
        pred_valid = out[valid_mask].view(-1)
        
        loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
        #loss = F.l1_loss(pred_valid, true_valid, reduction='sum')
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_valid_nodes += valid_mask.sum().item()
    
    avg_loss = total_loss / total_valid_nodes if total_valid_nodes > 0 else 0
    return avg_loss

@torch.no_grad()
def infer(net, X_seq, edge_index_seq, edge_attr_seq, lbls_seq, batch_size):
    net.eval()
    total_loss = 0
    total_valid_nodes = 0
    
    for i in range(0, len(X_seq), batch_size):
        batch_X = X_seq[i:i+batch_size]
        batch_edge_index = edge_index_seq[i:i+batch_size]
        batch_edge_attr = edge_attr_seq[i:i+batch_size]
        batch_lbls = lbls_seq[i:i+batch_size]
        
        out = net(batch_X, batch_edge_index, batch_edge_attr)
        
        # 创建有效节点掩码：node_type=1 且 throughput>0
        valid_mask = torch.stack([(x[:, 0] == 1) & (lbl > 0) for x, lbl in zip(batch_X, batch_lbls)])
        
        pred_valid = out[valid_mask]
        true_valid = torch.stack(batch_lbls)[valid_mask]
        pred_valid = out[valid_mask].view(-1)
        
        loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
        #loss = F.l1_loss(pred_valid, true_valid, reduction='sum')
        
        total_loss += loss.item()
        total_valid_nodes += valid_mask.sum().item()
    
    avg_loss = total_loss / total_valid_nodes if total_valid_nodes > 0 else 0
    return avg_loss

if __name__ == "__main__":
    device = torch.device("cpu")
    simulations = parse_xml_data("E:/data/onoff-120.xml")
    batch_size = 16
    if not simulations:
        print("Failed to parse XML data. Exiting.")
        exit()

    all_X, all_labels, all_edge_index, all_edge_attr = process_simulation_data(simulations)

    # Split dataset
    total_timesteps = len(all_X)
    train_size = int(0.6 * total_timesteps)
    val_size = int(0.2 * total_timesteps)
    
    train_X = all_X[:train_size]
    train_labels = all_labels[:train_size]
    train_edge_index = all_edge_index[:train_size]
    train_edge_attr = all_edge_attr[:train_size]
    
    val_X = all_X[train_size:train_size+val_size]
    val_labels = all_labels[train_size:train_size+val_size]
    val_edge_index = all_edge_index[train_size:train_size+val_size]
    val_edge_attr = all_edge_attr[train_size:train_size+val_size]
    
    test_X = all_X[train_size+val_size:]
    test_labels = all_labels[train_size+val_size:]
    test_edge_index = all_edge_index[train_size+val_size:]
    test_edge_attr = all_edge_attr[train_size+val_size:]

    net = PredNet(7, 7, 128)  # 7 个节点特征，7 个边特征，128 隐藏特征
    optimizer = optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-5)

    train_X = [X.to(device) for X in train_X]
    train_edge_attr = [ea.to(device) for ea in train_edge_attr]
    train_labels = [lbl.to(device) for lbl in train_labels]
    
    val_X = [X.to(device) for X in val_X]
    val_edge_attr = [ea.to(device) for ea in val_edge_attr]
    val_labels = [lbl.to(device) for lbl in val_labels]
    
    test_X = [X.to(device) for X in test_X]
    test_edge_attr = [ea.to(device) for ea in test_edge_attr]
    test_labels = [lbl.to(device) for lbl in test_labels]
    
    net = net.to(device)

    best_state = None
    best_epoch, best_val = 0, float('inf')
    patience = 20
    no_improve = 0
    for epoch in range(1):
        train_loss = train(net, train_X, train_edge_index, train_edge_attr, train_labels, optimizer, batch_size)
        val_loss = infer(net, val_X, val_edge_index, val_edge_attr, val_labels, batch_size)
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
    start_time = time.time()
    test_loss = infer(net, test_X, test_edge_index, test_edge_attr, test_labels, batch_size)
    end_time = time.time()
    test_time = end_time - start_time
    print(f"Final result: epoch: {best_epoch}, test loss: {test_loss:.5f}")
    print(f"Test loss calculation time: {test_time:.4f} seconds")
