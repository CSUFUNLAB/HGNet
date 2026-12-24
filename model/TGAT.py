import time
from copy import deepcopy
import torch
import torch.optim as optim
import torch.nn.functional as F
import torch.nn as nn
import numpy as np

from typing import Dict, List, Tuple
from process_hypergraph_data import parse_xml_data
from torch_geometric.nn import GATConv


def process_simulation_data(simulations):
    all_X, all_labels, all_edge_index, all_edge_attr = [], [], [], []
    
    for simulation in simulations:
        nodes = simulation['nodes']
        num_nodes = nodes.shape[0]
        
        # processed_nodes: [node_type, x, y, z, channel, snr, queue, flow_size, throughput]
        processed_nodes = np.zeros((num_nodes, 9))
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
      
        # link_nodes -> link_features 的字典
        link_dict = {tuple(link): features for link, features in zip(simulation['link_nodes'],
                                                                    simulation['link_features'])}

        # 处理 flow_paths 中的边
        for path in simulation['flow_paths']:
            # 第一个 STA-AP 边
            sta_node, ap_node = path[0], path[1]
            link = tuple(sorted([sta_node, ap_node]))
            if link not in added_links and link in link_dict:
                edge_index.append(list(link))
                edge_attr.append(link_dict[link])
                added_links.add(link)
    
            # AP-AP 边
            ap_node1, ap_node2 = path[1], path[2]
            link = tuple(sorted([ap_node1, ap_node2]))
            if link not in added_links and link in link_dict:
                edge_index.append(list(link))
                edge_attr.append(link_dict[link])
                added_links.add(link)

            # 第二个 STA-AP 边
            ap_node, sta_node = path[2], path[3]
            link = tuple(sorted([ap_node, sta_node]))
            if link not in added_links and link in link_dict:
                edge_index.append(list(link))
                edge_attr.append(link_dict[link])
                added_links.add(link)

        # 处理 flow_size：加到最后一个 STA 节点上
        for path, size in zip(simulation['flow_paths'], simulation['flow_sizes']):
            last_sta = None
            for node in reversed(path):
                if processed_nodes[node][0] == 1:  # STA 节点
                    last_sta = node
                    break
            if last_sta is not None:
                processed_nodes[last_sta][7] += size  # 第 8 维 flow_size

        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, dtype=torch.float)

        # 节点特征: 前 8 维
        X = torch.FloatTensor(processed_nodes[:, :8])
        # 标签: 最后一维 throughput
        labels = torch.FloatTensor(processed_nodes[:, -1])
        
        all_X.append(X)
        all_labels.append(labels)
        all_edge_index.append(edge_index)
        all_edge_attr.append(edge_attr)

    return all_X, all_labels, all_edge_index, all_edge_attr


class TimeEncode(nn.Module):
    """
    简化版 TGAT 时间编码：cos(W t)
    输入: t 形状 [T] (时间步索引)
    输出: [T, dim] 的时间嵌入
    """
    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(1, dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [T]
        t = t.view(-1, 1)              # [T, 1]
        return torch.cos(self.lin(t))  # [T, dim]


class PredNetTGAT(torch.nn.Module):
    """
    TGAT 风格模型：
    - 每个时间步上用 GATConv 做空间聚合
    - 然后在时间维度上，对同一个节点的不同时间表示做
      multi-head self-attention（带时间编码），代替 LSTM
    - 通过 attention mask 限制每个时间步最多只看最近 window_size 个历史时刻
    """
    def __init__(
        self,
        node_channels: int,
        edge_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_heads: int = 4,
        window_size: int = 3,
    ):
        super().__init__()
        self.window_size = window_size

        self.node_bn = torch.nn.BatchNorm1d(node_channels)
        self.edge_bn = torch.nn.BatchNorm1d(edge_channels)

        self.node_linear = torch.nn.Linear(node_channels, hidden_channels)
        self.edge_linear = torch.nn.Linear(edge_channels, hidden_channels)

        # 空间注意力：GATConv（TGAT 也是在 GAT 上加时间编码）
        self.gat_conv = GATConv(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            edge_dim=hidden_channels,
            heads=1,          # 简化：单头，输出维度 = hidden_channels
            concat=True
        )

        # 把空间输出映射到时序注意力空间
        self.proj = torch.nn.Linear(hidden_channels, out_channels)

        # 时间编码
        self.time_encoder = TimeEncode(out_channels)

        # 时间方向的多头注意力
        # 输入形状: [T, N, C] (seq_len, batch, embed_dim)
        self.temporal_attn = nn.MultiheadAttention(
            embed_dim=out_channels,
            num_heads=num_heads,
            batch_first=False   # 期望 [L, N, E]
        )

        self.fc = torch.nn.Linear(out_channels, 1)
        self.softplus = torch.nn.Softplus()

    def forward(self, X_seq, edge_index_seq, edge_attr_seq):
        """
        X_seq:          list[Tensor], len = T, 每个 [N, node_channels]
        edge_index_seq: list[LongTensor]
        edge_attr_seq:  list[Tensor]

        返回:
            out: [T, N, 1]
        """
        # ---------- 1) 每个时间步做一次 GAT 空间聚合 ----------
        spatial_outputs = []
        for X, edge_index, edge_attr in zip(X_seq, edge_index_seq, edge_attr_seq):
            # BN: [N, C]
            X = self.node_bn(X)
            edge_attr = self.edge_bn(edge_attr)

            # 线性映射到 hidden
            Xh = self.node_linear(X)
            eh = self.edge_linear(edge_attr)

            # GAT 空间聚合
            h = F.relu(self.gat_conv(Xh, edge_index, eh))  # [N, hidden]
            spatial_outputs.append(h)

        # [T, N, hidden_channels]
        h = torch.stack(spatial_outputs, dim=0)

        # ---------- 2) 加时间编码，做时间注意力 ----------
        h = self.proj(h)   # [T, N, C]
        T, N, C = h.size()
        device = h.device

        # 这里直接用 0,1,...,T-1 做时间戳（每个快照一个时刻）
        times = torch.arange(T, dtype=torch.float32, device=device)  # [T]
        t_enc = self.time_encoder(times)                              # [T, C]

        # 加到每个节点特征上
        h = h + t_enc.unsqueeze(1)   # [T, 1, C] → [T, N, C]

        # MultiheadAttention 期望 [L, N, E]，我们已经是这个形状
        # 构造时间窗口 mask: 只允许 attend 最近 window_size 个历史时刻
        idx = torch.arange(T, device=device)
        # delta[t, s] = t - s, 行: target time, 列: source time
        delta = idx.view(-1, 1) - idx.view(1, -1)  # [T, T]

        # 不允许的：未来 (delta < 0) 或 距离太远 (delta >= window_size)
        invalid = (delta < 0) | (delta >= self.window_size)  # [T, T] bool
        # MultiheadAttention 的 float mask: 不合法位置加上一个大负数
        attn_mask = invalid.float() * -1e9

        # 时间维度自注意力
        # 输出形状仍是 [T, N, C]
        h_attn, _ = self.temporal_attn(h, h, h, attn_mask=attn_mask)

        # ---------- 3) 映射到标量并 softplus ----------
        out = self.fc(h_attn)        # [T, N, 1]
        out = self.softplus(out)
        return out


def train_tgat(net, X_seq, edge_index_seq, edge_attr_seq, lbls_seq, optimizer):
    """
    整个训练序列一次性送入 TGAT：
    - 网络内部用时间注意力，限制为最近 window_size 个时刻
    - loss 对所有时刻（可以选择忽略前 window_size-1 个）求平均
    """
    net.train()
    optimizer.zero_grad()

    # 前向：得到 [T, N, 1]
    out = net(X_seq, edge_index_seq, edge_attr_seq).squeeze(-1)  # [T, N]

    # 堆叠标签和节点特征，方便做 mask
    lbl_stack = torch.stack(lbls_seq, dim=0)           # [T, N]
    X_stack = torch.stack(X_seq, dim=0)                # [T, N, node_channels]

    # 有效节点：node_type=1 且 throughput>0
    valid_mask = (X_stack[..., 0] == 1) & (lbl_stack > 0)    # [T, N]

    # 如果你想完全忽略前 window_size-1 个时刻，也可以加上：
    if net.window_size > 1:
        valid_mask[: net.window_size - 1] = False

    if valid_mask.sum() == 0:
        return 0.0

    pred_valid = out[valid_mask]       # [M]
    true_valid = lbl_stack[valid_mask] # [M]

    # 与你原来一样，用 sum / 有效节点数
    loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
    #loss = F.l1_loss(pred_valid, true_valid, reduction='sum')
    num_valid = valid_mask.sum().item()

    loss.backward()
    optimizer.step()

    avg_loss = loss.item() / num_valid
    return avg_loss


@torch.no_grad()
def infer_tgat(net, X_seq, edge_index_seq, edge_attr_seq, lbls_seq):
    net.eval()

    out = net(X_seq, edge_index_seq, edge_attr_seq).squeeze(-1)  # [T, N]

    lbl_stack = torch.stack(lbls_seq, dim=0)  # [T, N]
    X_stack = torch.stack(X_seq, dim=0)       # [T, N, node_channels]

    valid_mask = (X_stack[..., 0] == 1) & (lbl_stack > 0)

    if net.window_size > 1:
        valid_mask[: net.window_size - 1] = False

    if valid_mask.sum() == 0:
        return 0.0

    pred_valid = out[valid_mask]
    true_valid = lbl_stack[valid_mask]

    loss = F.mse_loss(pred_valid, true_valid, reduction='sum')
    #loss = F.l1_loss(pred_valid, true_valid, reduction='sum')
    num_valid = valid_mask.sum().item()
    avg_loss = loss.item() / num_valid
    return avg_loss


if __name__ == "__main__":
    device = torch.device("cpu")
    simulations = parse_xml_data("E:/data/onoff-60.xml")

    if not simulations:
        print("Failed to parse XML data. Exiting.")
        exit()

    all_X, all_labels, all_edge_index, all_edge_attr = process_simulation_data(simulations)

    # 按时间拆分数据集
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

    # 搬到 device 上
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
    
    # TGAT 风格网络：
    # - 节点特征 8 维，边特征 4 维
    # - 空间 hidden = 128，时序 out_channels = 128
    # - 时间注意力头数 4，窗口大小 3（只看最近 3 个时刻）
    net = PredNetTGAT(
        node_channels=8,
        edge_channels=4,
        hidden_channels=128,
        out_channels=128,
        num_heads=4,
        window_size=3,
    ).to(device)

    optimizer = optim.Adam(net.parameters(), lr=0.001, weight_decay=1e-5)

    best_state = None
    best_epoch, best_val = 0, float('inf')
    num_epochs = 10

    for epoch in range(num_epochs):
        train_loss = train_tgat(net, train_X, train_edge_index, train_edge_attr, train_labels, optimizer)
        val_loss = infer_tgat(net, val_X, val_edge_index, val_edge_attr,  val_labels)
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Epoch: {epoch}, Train Loss: {train_loss:.5f}, Val Loss: {val_loss:.5f}, LR: {current_lr:.6f}")
    
        if val_loss < best_val:
            print(f"Update best: {val_loss:.5f}")
            best_epoch, best_val = epoch, val_loss
            best_state = deepcopy(net.state_dict())

    print(f"\nTraining finished! Best val: {best_val:.5f} at epoch {best_epoch}")
    net.load_state_dict(best_state)

    # 测试
    start_time = time.time()
    test_loss = infer_tgat(net, test_X, test_edge_index, test_edge_attr, test_labels)
    end_time = time.time()
    test_time = end_time - start_time
    
    print(f"Final result: epoch: {best_epoch}, test loss: {test_loss:.5f}")
    print(f"Test loss calculation time: {test_time:.4f} seconds")
