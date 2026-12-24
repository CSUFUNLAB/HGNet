import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from process_hypergraph_data import parse_xml_data

def process_simulation_data(simulations):
    all_X, all_labels = [], []
    
    for simulation in simulations:
        nodes = simulation['nodes']
        num_nodes = nodes.shape[0]
        
        processed_nodes = np.zeros((num_nodes, 3))  # node_type, SINR, and throughput
        for i, node in enumerate(nodes):
            id, node_type, position, channel, snr, queue, throughput = node
            processed_nodes[i] = [node_type, snr, throughput]  # Using SNR as SINR
        
        # Filter for STA nodes (node_type=1) with positive throughput
        mask = (processed_nodes[:, 0] == 1) & (processed_nodes[:, 2] > 0)
        filtered_nodes = processed_nodes[mask]
        
        if filtered_nodes.shape[0] > 0:  # Check if there are any valid nodes
            X = filtered_nodes[:, 1].reshape(-1, 1)  # SINR
            labels = filtered_nodes[:, 2]  # throughput
            
            all_X.append(X)
            all_labels.append(labels)

    return all_X, all_labels

def train(model, X, y):
    X_concat = np.vstack(X)
    y_concat = np.concatenate(y)
    model.fit(X_concat, y_concat)
    return model

def infer(model, X, y):
    X_concat = np.vstack(X)
    y_concat = np.concatenate(y)
    y_pred = model.predict(X_concat)
    mse = mean_squared_error(y_concat, y_pred)
    return mse

if __name__ == "__main__":
    simulations = parse_xml_data("E:/data/onoff_1.xml")
    if not simulations:
        print("Failed to parse XML data. Exiting.")
        exit()

    all_X, all_labels = process_simulation_data(simulations)

    # Split dataset
    total_timesteps = len(all_X)
    train_size = int(0.6 * total_timesteps)
    val_size = int(0.2 * total_timesteps)
    
    train_X = all_X[:train_size]
    train_labels = all_labels[:train_size]
    
    val_X = all_X[train_size:train_size+val_size]
    val_labels = all_labels[train_size:train_size+val_size]
    
    test_X = all_X[train_size+val_size:]
    test_labels = all_labels[train_size+val_size:]

    model = LinearRegression()

    # Train the model
    trained_model = train(model, train_X, train_labels)

    # Evaluate on validation set
    val_mse = infer(trained_model, val_X, val_labels)
    print(f"Validation MSE: {val_mse:.5f}")

    # Evaluate on test set
    test_mse = infer(trained_model, test_X, test_labels)
    print(f"Test MSE: {test_mse:.5f}")