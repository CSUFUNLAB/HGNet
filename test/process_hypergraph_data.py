import xml.etree.ElementTree as ET
import numpy as np

def safe_float(value, default=0.0):
    if value is None or value == '':
        return default
    try:
        return float(value)
    except ValueError:
        return default

def parse_xml_data(xml_file_path):
    tree = ET.parse(xml_file_path)
    root = tree.getroot()
   
    simulations = []
    for simulation in root.findall('simulation'):
        sim_time = float(simulation.get('time'))
        
        # 解析节点数据为矩阵
        nodes = []
        for node in simulation.findall('node'):
            node_data = [
                int(node.get('id')),
                int(node.get('node_type')),
                node.get('position'),
                int(node.get('channel')),
                safe_float(node.get('snr')),
                safe_float(node.get('queue')),
                safe_float(node.get('throughput', '0'))
            ]
            nodes.append(node_data)
        
        # 将节点列表转换为 NumPy 数组
        nodes_matrix = np.array(nodes)
       
        networks = []
        for network in simulation.findall('network'):
            network_nodes = [int(x) for x in network.get('node').split(',')]
            networks.append(network_nodes)
       
        flow_paths = []
        flow_sizes = []
        for flow in simulation.findall('flow'):
            path = [int(x) for x in flow.get('path').split(',')]
            size = float(flow.get('size'))
            flow_paths.append(path)
            flow_sizes.append(size)
       
        link_nodes = []
        link_features = []
        for distance in simulation.findall('distance'):
            nodes = [int(x) for x in distance.get('node')[1:-1].split(',')]
            features = [float(x) for x in distance.get('feature')[1:-1].split(',')]
            link_nodes.append(nodes)
            link_features.append(features)
       
        simulations.append({
            'time': sim_time,
            'nodes': nodes_matrix,
            'networks': networks,
            'flow_paths': flow_paths,
            'flow_sizes': flow_sizes,
            'link_nodes': link_nodes,
            'link_features': link_features
        })
   
    return simulations
