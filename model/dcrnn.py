import time
from copy import deepcopy
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np


from typing import Dict, List, Tuple
from process_hypergraph_data import parse_xml_data
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric_temporal.nn.recurrent import DCRNN
from torch_geometric.utils import add_self_loops


def process_simulation_data(simulations):
    all_X, all_labels, all_edge_index, all_edge_attr,node_types = [], [], [], [], []
    
    for simulation in simulations:
        nodes = simulation['nodes']
        num_nodes = nodes.shape[0]
        
        processed_nodes = np.zeros((num_nodes, 9))  # id, node_type, x, y, z, channel, snr
        for i, node in enumerate(nodes):
            id, node_type, position, channel, snr, queue, throughput = node
            id = int(id)
            x, y, z = map(float, position.split(','))
            channel = float(channel)
            snr = float(snr)
            throughput = float(throughput)
            processed_nodes[i] = [node_type, x, y, z, channel, snr, queue, 0, throughput]
        
        edge_index = []
        edge_attr = []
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
                    edge_index.append(list(link))
                    edge_attr.append(link_dict[link])
                    added_links.add(link)
    
            # 处理 AP-AP 边
            ap_node1, ap_node2 = path[1], path[2]
            link = tuple(sorted([ap_node1, ap_node2]))
            if link not in added_links:
                if link in link_dict:
                    edge_index.append(list(link))
                    edge_attr.append(link_dict[link])
                    added_links.add(link)

            # 处理第二个 STA-AP 边
            ap_node, sta_node = path[2], path[3]
            link = tuple(sorted([ap_node, sta_node]))
            if link not in added_links:
                if link in link_dict:
                    edge_index.append(list(link))
                    edge_attr.append(link_dict[link])
                    added_links.add(link)

        # 处理 flow_size
        for path, size in zip(simulation['flow_paths'], simulation['flow_sizes']):
            last_sta = None
            for node in reversed(path):
                if processed_nodes[node][0] == 1:  # 如果是 STA 节点
                    last_sta = node
                    break
            if last_sta is not None:
                processed_nodes[last_sta][7] += size  # 添加 flow_size

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

        # --- 给每个节点加 self-loop，edge_attr 也一起加 ---
        num_nodes = processed_nodes.shape[0]
        edge_index, edge_attr = add_self_loops(
           edge_index,
           edge_attr=edge_attr,   # 传入原来的边特征
           fill_value=0.0,        # 自环的边特征用 0 填（或者你想要的默认值）
           num_nodes=num_nodes,
        )

        X = torch.FloatTensor(processed_nodes[:, :8])
        labels = torch.FloatTensor(processed_nodes[:, -1])
        
        all_X.append(X)
        all_labels.append(labels)
        all_edge_index.append(edge_index)
        all_edge_attr.append(edge_attr)

    return all_X, all_labels, all_edge_index, all_edge_attr

class PredNet(torch.nn.Module):
    def __init__(self, node_channels, edge_channels, hidden_channels, K):
        super().__init__()
        # 节点 / 边特征预处理
        self.node_bn = torch.nn.BatchNorm1d(node_channels)
        self.edge_bn = torch.nn.BatchNorm1d(edge_channels)

        self.node_linear = torch.nn.Linear(node_channels, hidden_channels)
        self.edge_linear = torch.nn.Linear(edge_channels, hidden_channels)
        # 多维边特征 -> 1 维边权
        self.edge_weight_linear = torch.nn.Linear(hidden_channels, 1)

        self.dcrnn = DCRNN(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            K=K
        )

        self.fc = torch.nn.Linear(hidden_channels, 1)
        self.softplus = torch.nn.Softplus()

    def forward(self, X_seq, edge_index_seq, edge_attr_seq):
        H = None
        outputs = []

        for X, edge_index, edge_attr in zip(X_seq, edge_index_seq, edge_attr_seq):
            # --- 节点特征 ---
            X = self.node_bn(X)
            X = self.node_linear(X)     # [N, hidden]

            # --- 边特征 -> “有界”的正边权 ---
            edge_attr = self.edge_bn(edge_attr)
            edge_attr = self.edge_linear(edge_attr)
            raw_w = self.edge_weight_linear(edge_attr).squeeze(-1)   # [E]

            # 用 sigmoid 把值压到 (0,1)
            edge_weight = torch.sigmoid(raw_w)                 # (0,1)

            # 一步 DCRNN
            H = self.dcrnn(X, edge_index, edge_weight=edge_weight, H=H)
            outputs.append(H)

        x = torch.stack(outputs, dim=0)   # [T, N, hidden]
        x = self.fc(x)                    # [T, N, 1]
        x = self.softplus(x)
        return x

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
        
        pred_valid = out.view(-1)[valid_mask.view(-1)]
        true_valid = torch.cat(batch_lbls)[valid_mask.view(-1)]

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
        
        pred_valid = out.view(-1)[valid_mask.view(-1)]
        true_valid = torch.cat(batch_lbls)[valid_mask.view(-1)]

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

    net = PredNet(
    node_channels=8,
    edge_channels=4,
    hidden_channels=128,
    K=3
    )
    optimizer = optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-5)

    train_X = [X.to(device) for X in train_X]
    train_edge_index = [edge_index.to(device) for edge_index in train_edge_index]
    train_edge_attr = [attr.to(device) for attr in train_edge_attr]
    train_labels = [lbl.to(device) for lbl in train_labels]
    
    val_X = [X.to(device) for X in val_X]
    val_edge_index = [edge_index.to(device) for edge_index in val_edge_index]
    val_edge_attr = [attr.to(device) for attr in val_edge_attr]
    val_labels = [lbl.to(device) for lbl in val_labels]
    
    test_X = [X.to(device) for X in test_X]
    test_edge_index = [edge_index.to(device) for edge_index in test_edge_index]
    test_edge_attr = [attr.to(device) for attr in test_edge_attr]
    test_labels = [lbl.to(device) for lbl in test_labels]
    
    net = net.to(device)

    best_state = None
    best_epoch, best_val = 0, float('inf')
    for epoch in range(1):
        train_loss = train(net, train_X, train_edge_index, train_edge_attr, train_labels, optimizer, batch_size)
        val_loss = infer(net, val_X, val_edge_index, val_edge_attr,  val_labels, batch_size)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch: {epoch}, Train Loss: {train_loss:.5f}, Val Loss: {val_loss:.5f}, LR: {current_lr:.6f}")
    
        if val_loss < best_val:
            print(f"Update best: {val_loss:.5f}")
            best_epoch, best_val = epoch, val_loss
            best_state = deepcopy(net.state_dict())

    print(f"\nTraining finished! Best val: {best_val:.5f}")
    net.load_state_dict(best_state)
    # 记录开始时间
    start_time = time.time()
    
    test_loss = infer(net, test_X, test_edge_index, test_edge_attr, test_labels, batch_size)
    
    # 记录结束时间并计算耗时
    end_time = time.time()
    test_time = end_time - start_time
    
    print(f"Final result: epoch: {best_epoch}, test loss: {test_loss:.5f}")
    print(f"Test loss calculation time: {test_time:.4f} seconds")
    