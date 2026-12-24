import time
from copy import deepcopy
import torch
import torch.optim as optim
import torch.nn.functional as F
import numpy as np

from dhg.random import set_seed
from process_hypergraph_data import parse_xml_data
from torch_geometric.nn import MetaLayer

def process_simulation_data(simulations):
    all_X, all_labels, all_edge_index, all_edge_attr, node_types = [], [], [], [], []
    
    for simulation in simulations:
        nodes = simulation['nodes']
        num_nodes = nodes.shape[0]
       
        processed_nodes = np.zeros((num_nodes, 8))
        for i, node in enumerate(nodes):
            id, node_type, position, channel, snr, queue, throughput = node
            x, y, z = map(float, position.split(','))
            processed_nodes[i] = [node_type, x, y, z, channel, snr, queue, throughput]

        # 创建字典来存储原始的link_nodes和link_features
        link_dict = {tuple(link): features for link, features in zip(simulation['link_nodes'], simulation['link_features'])}

        link_nodes = []
        link_attr = []
        # 初始化一个集合来跟踪已添加的链接
        added_links = set()

        # 处理 flow_paths 中的边
        for path in simulation['flow_paths']:
            for i in range(len(path) - 1):
                node1, node2 = path[i], path[i+1]
                link = tuple(sorted([node1, node2]))
                if link not in added_links:
                    if link in link_dict:
                        link_nodes.append(list(link))
                        link_attr.append(link_dict[link])
                        added_links.add(link)
        
        # 为每个network添加特征
        network_features = []
        for network in simulation['networks']:
            first_node = network[0]
            channel = processed_nodes[first_node][4]
            channel = int(channel)
            network_features.append(channel)
       
        X = torch.FloatTensor(processed_nodes[:, :7])
        labels = torch.FloatTensor(processed_nodes[:, -1])
        node_types.append(processed_nodes[:, 0])

        # 处理边和边特征
        edge_index = []
        edge_attr = []
        
        # 处理流量路径 (类型 0)
        for path, size in zip(simulation['flow_paths'], simulation['flow_sizes']):
            edge_index.append(path)
            edge_attr.append([0, size, 0, 0, 0, 0, 0])  # 边类型, 流量大小, 其他为0
        
        # 处理网络 (类型 1)
        for network in simulation['networks']:
            first_node = network[0]
            channel = int(processed_nodes[first_node][4])
            edge_index.append(network)
            edge_attr.append([1, 0, channel, 0, 0, 0, 0])  # 边类型, 网络特征, 其他为0
        
        # 处理链路 (类型 2)
        for link, features in link_dict.items():
            edge_index.append(list(link))
            edge_attr.append([2, 0, 0] + features)  # 边类型, 链路特征

        all_X.append(X)
        all_labels.append(labels)
        all_edge_index.append(edge_index)
        all_edge_attr.append(torch.FloatTensor(edge_attr))

    return all_X, all_labels, all_edge_index, all_edge_attr, node_types

class EdgeModel(torch.nn.Module):
    def __init__(self, node_features, edge_features, hidden_features):
        super(EdgeModel, self).__init__()
        self.max_nodes = 17
        self.node_features = node_features
        self.edge_features = edge_features
        self.update = torch.nn.Sequential(
            torch.nn.Linear(edge_features + node_features * self.max_nodes, hidden_features),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_features, edge_features)
        )

    def forward(self, x, edge_index, edge_attr):
        edge_features_list = []
        
        for i, edge in enumerate(edge_index):
            # 获取所有相关节点的特征
            node_features = x[edge]
            
            # 将节点特征展平
            flat_node_features = node_features.view(-1)
            
            # 如果节点数量不足 max_nodes，进行填充
            if len(edge) < self.max_nodes:
                padding_size = (self.max_nodes - len(edge)) * self.node_features
                padding = torch.zeros(padding_size, device=x.device)
                flat_node_features = torch.cat([flat_node_features, padding])
            
            # 如果节点数量超过 max_nodes，进行截断
            elif len(edge) > self.max_nodes:
                flat_node_features = flat_node_features[:self.max_nodes * self.node_features]
            
            # 拼接边特征和所有节点特征
            combined_features = torch.cat([edge_attr[i], flat_node_features])
            
            edge_features_list.append(combined_features)
        
        # 将所有边的特征堆叠成一个批次
        edge_features_batch = torch.stack(edge_features_list)
        
        # 更新边特征
        return self.update(edge_features_batch)

class NodeModel(torch.nn.Module):
    def __init__(self, node_features, edge_features, hidden_features, max_nodes_per_edge=16):
        super(NodeModel, self).__init__()
        self.max_nodes_per_edge = max_nodes_per_edge
        self.edge_node_mlp = torch.nn.Sequential(
            torch.nn.Linear(edge_features + node_features * max_nodes_per_edge, hidden_features),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_features, hidden_features)
        )
        self.node_mlp = torch.nn.Sequential(
            torch.nn.Linear(node_features + hidden_features, hidden_features),
            torch.nn.ReLU(),
            torch.nn.Linear(hidden_features, node_features)
        )

    def forward(self, x, edge_index, edge_attr):
        num_nodes = x.size(0)
        updated_features = []

        for i in range(num_nodes):
            # 找到包含当前节点的所有边
            relevant_edges = [idx for idx, edge in enumerate(edge_index) if i in edge]
            
            if relevant_edges:
                edge_node_features = []
                for idx in relevant_edges:
                    edge = edge_index[idx]
                    other_nodes = [node for node in edge if node != i]
                    
                    # 收集边特征和边上除原节点外的所有节点特征
                    edge_feature = edge_attr[idx]
                    other_node_features = x[other_nodes]
                    
                    # 如果其他节点数量不足 max_nodes_per_edge，进行填充
                    if len(other_nodes) < self.max_nodes_per_edge:
                        padding = torch.zeros((self.max_nodes_per_edge - len(other_nodes), x.size(1)), device=x.device)
                        other_node_features = torch.cat([other_node_features, padding], dim=0)
                    elif len(other_nodes) > self.max_nodes_per_edge:
                        other_node_features = other_node_features[:self.max_nodes_per_edge]
                    
                    # 直接拼接边特征和其他节点特征，不进行聚合
                    combined = torch.cat([edge_feature, other_node_features.view(-1)])
                    updated = self.edge_node_mlp(combined.unsqueeze(0))
                    edge_node_features.append(updated)

                # 聚合所有相关边的更新特征
                aggregated_features = torch.mean(torch.cat(edge_node_features, dim=0), dim=0)
                
                # 拼接原节点特征和聚合的特征，再次通过MLP更新
                final_features = torch.cat([x[i], aggregated_features])
                updated_feature = self.node_mlp(final_features.unsqueeze(0))
            else:
                # 如果没有相关的边，只使用节点自身的特征
                updated_feature = self.node_mlp(torch.cat([x[i], torch.zeros(self.node_mlp[0].in_features - x[i].size(0), device=x.device)]).unsqueeze(0))

            updated_features.append(updated_feature)

        return torch.cat(updated_features, dim=0)

class PredNet(torch.nn.Module):
    def __init__(self, node_features, edge_features, hidden_features):
        super(PredNet, self).__init__()
        self.edge_model = EdgeModel(node_features, edge_features, hidden_features)
        self.node_model = NodeModel(node_features, edge_features, hidden_features)
        self.lstm = torch.nn.LSTM(node_features, hidden_features, num_layers=2, batch_first=True)
        self.fc = torch.nn.Linear(hidden_features, 1)
        self.softplus = torch.nn.Softplus()

    def forward(self, X_seq, edge_index_seq, edge_attr_seq):
        outputs = []
        for X, edge_index, edge_attr in zip(X_seq, edge_index_seq, edge_attr_seq):
            # 更新边特征
            edge_attr = self.edge_model(X, edge_index, edge_attr)
            # 更新节点特征
            X = self.node_model(X, edge_index, edge_attr)
            outputs.append(X)
        
        x = torch.nn.utils.rnn.pad_sequence(outputs, batch_first=True)
        x, _ = self.lstm(x)
        x = self.fc(x)
        return self.softplus(x)

def scatter_mean(src, index, dim=0, dim_size=None):
    if dim_size is None:
        dim_size = index.max().item() + 1

    output = torch.zeros(dim_size, src.size(1), device=src.device)
    count = torch.zeros(dim_size, device=src.device)
    
    output.scatter_add_(dim, index.unsqueeze(-1).expand_as(src), src)
    count.scatter_add_(dim, index, torch.ones_like(index, dtype=torch.float))
    
    count = count.clamp(min=1)  # 避免除以零
    output = output / count.unsqueeze(-1)
    
    return output


def train(net, X_seq, edge_index_seq, edge_attr_seq, lbls_seq, optimizer, batch_size=32):
    net.train()
    total_loss = 0
    total_sta_nodes = 0
    
    for i in range(0, len(X_seq), batch_size):
        optimizer.zero_grad()
        batch_X = X_seq[i:i+batch_size]
        batch_edge_index = edge_index_seq[i:i+batch_size]
        batch_edge_attr = edge_attr_seq[i:i+batch_size]
        batch_lbls = lbls_seq[i:i+batch_size]
        
        # 对每个序列单独进行处理
        batch_outs = []
        for x, hg, edge_attr in zip(batch_X, batch_edge_index, batch_edge_attr):
            out = net([x], [hg], [edge_attr])  # 处理单个样本
            batch_outs.append(out.squeeze(0))
        
        # 找到这个批次中最长的序列长度
        max_seq_len = max(len(out) for out in batch_outs)
        
        # 动态计算 sta_mask
        sta_mask = torch.zeros(max_seq_len, dtype=torch.bool, device=batch_X[0].device)
        for x in batch_X:
            sta_mask[:len(x)] |= (x[:, 0] == 1)  # 假设第一列表示节点类型，1 表示 STA 节点
        
        # 计算最大静态节点数
        max_sta_nodes = sta_mask.sum().item()
        
        # 创建张量，padded_outs 和 padded_lbls 使用 max_seq_len，new_mask 使用 max_sta_nodes
        padded_outs = torch.zeros(len(batch_outs), max_seq_len, 1, device=batch_X[0].device)
        padded_lbls = torch.zeros(len(batch_lbls), max_seq_len, device=batch_X[0].device)
        new_mask = torch.zeros(len(batch_outs), max_sta_nodes, dtype=torch.bool, device=batch_X[0].device)
        
        for j, (out, lbl) in enumerate(zip(batch_outs, batch_lbls)):
            seq_len = len(out)
            padded_outs[j, :seq_len] = out
            padded_lbls[j, :seq_len] = lbl
            
            # 只选择静态节点
            sta_indices = sta_mask[:seq_len].nonzero().squeeze()
            num_sta = min(len(sta_indices), max_sta_nodes)
            new_mask[j, :num_sta] = True
        
        # 应用掩码
        valid_mask = new_mask
        pred_valid = padded_outs[:, sta_mask][:, :max_sta_nodes][valid_mask]
        true_valid = padded_lbls[:, sta_mask][:, :max_sta_nodes][valid_mask]
        pred_valid = pred_valid.squeeze(-1)

        # 确保形状匹配
        assert pred_valid.shape == true_valid.shape, "Shapes of pred_valid and true_valid do not match"
        
        # 只在标签大于0时计算损失
        valid_indices = true_valid > 0
        pred_valid = pred_valid[valid_indices]
        true_valid = true_valid[valid_indices]
        
        loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_sta_nodes += valid_indices.sum().item()
    
    avg_loss = total_loss / total_sta_nodes if total_sta_nodes > 0 else 0
    return avg_loss


@torch.no_grad()
def infer(net, X_seq, edge_index_seq, edge_attr_seq, lbls_seq, batch_size=32):
    net.eval()
    total_loss = 0
    total_sta_nodes = 0
    
    for i in range(0, len(X_seq), batch_size):
        batch_X = X_seq[i:i+batch_size]
        batch_edge_index = edge_index_seq[i:i+batch_size]
        batch_edge_attr = edge_attr_seq[i:i+batch_size]
        batch_lbls = lbls_seq[i:i+batch_size]
        
        # 对每个序列单独进行处理
        batch_outs = []
        for x, hg, edge_attr in zip(batch_X, batch_edge_index, batch_edge_attr):
            out = net([x], [hg], [edge_attr])  # 处理单个样本
            batch_outs.append(out.squeeze(0))
        
        # 找到这个批次中最长的序列长度
        max_seq_len = max(len(out) for out in batch_outs)
        
        # 动态计算 sta_mask
        sta_mask = torch.zeros(max_seq_len, dtype=torch.bool, device=batch_X[0].device)
        for x in batch_X:
            sta_mask[:len(x)] |= (x[:, 0] == 1)  # 假设第一列表示节点类型，1 表示 STA 节点
        
        # 计算最大静态节点数
        max_sta_nodes = sta_mask.sum().item()
        
        # 创建张量，padded_outs 和 padded_lbls 使用 max_seq_len，new_mask 使用 max_sta_nodes
        padded_outs = torch.zeros(len(batch_outs), max_seq_len, 1, device=batch_X[0].device)
        padded_lbls = torch.zeros(len(batch_lbls), max_seq_len, device=batch_X[0].device)
        new_mask = torch.zeros(len(batch_outs), max_sta_nodes, dtype=torch.bool, device=batch_X[0].device)
        
        for j, (out, lbl) in enumerate(zip(batch_outs, batch_lbls)):
            seq_len = len(out)
            padded_outs[j, :seq_len] = out
            padded_lbls[j, :seq_len] = lbl
            
            # 只选择静态节点
            sta_indices = sta_mask[:seq_len].nonzero().squeeze()
            num_sta = min(len(sta_indices), max_sta_nodes)
            new_mask[j, :num_sta] = True
        
        # 应用掩码
        valid_mask = new_mask
        pred_valid = padded_outs[:, sta_mask][:, :max_sta_nodes][valid_mask]
        true_valid = padded_lbls[:, sta_mask][:, :max_sta_nodes][valid_mask]
        pred_valid = pred_valid.squeeze(-1)

        # 确保形状匹配
        assert pred_valid.shape == true_valid.shape, "Shapes of pred_valid and true_valid do not match"
        
        # 只在标签大于0时计算损失
        valid_indices = true_valid > 0
        pred_valid = pred_valid[valid_indices]
        true_valid = true_valid[valid_indices]
        
        loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
        
        total_loss += loss.item()
        total_sta_nodes += valid_indices.sum().item()
    
    avg_loss = total_loss / total_sta_nodes if total_sta_nodes > 0 else 0
    return avg_loss

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    simulations = parse_xml_data("E:/data/onoff_2.xml")
    batch_size = 16
    if not simulations:
        print("Failed to parse XML data. Exiting.")
        exit()

    all_X, all_labels, all_edge_index, all_edge_attr, node_types = process_simulation_data(simulations)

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
    patience = 100
    no_improve = 0
    for epoch in range(200):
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
    test_loss = infer(net, test_X, test_edge_index, test_edge_attr, test_labels, batch_size)
    print(f"Final result: epoch: {best_epoch}, test loss: {test_loss:.5f}")
