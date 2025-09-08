"""

This is a python script to perform ANN surrogation in sciantix.

@author G. Nicodemo

"""

""" ------------------- Import requiered depedencies ------------------- """

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import itertools
import time
import csv
import os
from scipy.interpolate import griddata
import json
from matplotlib.colors import LogNorm
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, as_completed

""" ------------------- Main class to perform ANN surrogation ------------------- """

class compute_network():
    """
    Class to compute neural networks with normalization of input and optimization of network architecture
    """
    
    def __init__(self, X: np.ndarray, y: np.ndarray, normalize = {'x': None, 'y': False}, labels = {'x': None, 'y': None}):
        """
        Args:
            X (np.ndarray): input data
            y (np.ndarray): output data
            normalize (dict, optional): Option to normalize input/output data. Defaults to {'x': None, 'y': False}.
            labels(dict, optional): Option to provide vectors of label for input output data. Defaults to None
        """
        
        self.n_datapoints = X.shape[0]
        self.input_n_features = X.shape[1]
        if len(y.shape) == 1:
            # If y is 1D, skip the check for the second dimension
            self.output_n_features = 1
        else:
            # If y is 2D, check the number of columns (features)
            self.output_n_features = y.shape[1]
        self.normalize_x = normalize['x']
        self.normalize_y = normalize['y']
        self.Xdata = X
        self.Ydata = y
        self.labelx = labels['x']
        self.labely = labels['y']
    
    def normalization(self):
        """
        Method to normalize the dataset

        Returns:
            Xtrain, Ytrain: normalized input/output data
        """
        
        # Input normalization
        if self.normalize_x == 'min-max':
            self.Xtrain = (self.Xdata - self.Xdata.min(axis=0)) / (self.Xdata.max(axis=0) - self.Xdata.min(axis=0))
        elif self.normalize_x == 'std':
            self.Xtrain = (self.Xdata - self.Xdata.mean(axis=0)) / self.Xdata.std(axis=0)
        elif self.normalize_x == 'log':
            print("Applying log normalization to input data.")
            self.Xtrain = np.log(self.Xdata + 1e-6)  # Adding small constant to avoid log(0)
        else:
            self.Xtrain = self.Xdata
            
        # Output normalization
        if self.normalize_y == 'min-max':
            self.Ytrain = (self.Ydata - self.Ydata.min(axis=0)) / (self.Ydata.max(axis=0) - self.Ydata.min(axis=0))
        elif self.normalize_y == 'std':
            self.Ytrain = (self.Ydata - self.Ydata.mean(axis=0)) / self.Ydata.std(axis=0)
        elif self.normalize_y == 'log':
            print("Applying log normalization to output data.")
            self.Ytrain = np.log(self.Ydata + 1e-6)  # Adding small constant to avoid log(0)
        else:
            self.Ytrain = self.Ydata


    def ANN_calculation(self, layout = [1, 10], split_size = [80, 10, 10], learning_r = 0.005, save_pth = True, epochs = 100, stop_conv = False,
                        fix_seed = False, Show = False, filename = "Plot.png", filepath = "Network.pth", patience = 5, minStop = 1e-6):
        """
        Method to compute and evaluate a network

        Args:
            layout (list, optional): [Layers, Nodes]. Defaults to [1, 10].
            split_size (list, optional): Splitting of data among train-test-validation. Defaults to [80, 10, 10].
            learning_r (float, optional): Setting of learning coefficient for the weights update. Defaults to 0.005.
            save_pth (bool, optional): Enable save of network file. Defaults to True.
            epochs (int, optional): Setting of epochs. Defaults to 1000.
            stop_conv (bool, optional): Enable training stop if weights are stable. Defaults to False.
            fix_seed (bool, optional): Enable fixed seed, for reproducibility. Defaults to False.
            Show (bool, optional): Enable plot show. Defaults to False.
            filename (str, optional): Name to save plots. Defaults to "Plot.png".
            filepath (str, optional): Name to save network file. Defaults to "Network".
            patience (int, optional): Number of epochs to wait after minStop value has been reached
            minStop (float, optional): Error target value to stop the training

        Returns:
            model_eval: trained network
            best_test_loss: MSe of the network against the test database
            val_loss: MSe of the network against the validation database
        """
        
        # Train, validation, and test split
        split_train = split_size[0] / 100
        split_test = split_size[1] / 100
        split_val = split_size[2] / 100
        ratio_val_test = split_size[2] / (split_size[1] + split_size[2])
        
        seed = 50 if fix_seed else None
        
        inputs_train, inputs_temp, outputs_train, outputs_temp = train_test_split(self.Xtrain, self.Ytrain, test_size=split_test + split_val, random_state=seed)
        inputs_val, inputs_test, outputs_val, outputs_test = train_test_split(inputs_temp, outputs_temp, test_size=ratio_val_test, random_state=seed)

        # Convert to tensors
        inputs_train = torch.tensor(inputs_train, dtype=torch.float32)
        inputs_val = torch.tensor(inputs_val, dtype=torch.float32)
        inputs_test = torch.tensor(inputs_test, dtype=torch.float32)
        outputs_train = torch.tensor(outputs_train, dtype=torch.float32)
        outputs_val = torch.tensor(outputs_val, dtype=torch.float32)
        outputs_test = torch.tensor(outputs_test, dtype=torch.float32)
        
        # Storing of the layout
        self.model_layout = layout
        
        if self.output_n_features == 1:
                print(f"\nTraining network for output {self.labely} ")
                # Prepare the outputs for the current column
                outputs_train_single = outputs_train.reshape(-1, 1)
                outputs_val_single = outputs_val.reshape(-1, 1)

                # Create model for this specific output column
                model = create_model(num_layers=self.model_layout[0], num_nodes=self.model_layout[1], input_size=self.input_n_features, output_size=1)
                
                # Train and evaluate this specific model
                model_eval, best_test_loss, stop_epoch = train_model(inputs_train, inputs_test, outputs_train_single, outputs_test.reshape(-1, 1), model, learning_r, epochs, stop_conv, save_pth, filepath, patience, minStop)

                val_loss = evaluate_model_val(model_eval, inputs_val, outputs_val_single) 
                residuals, mape, mae = evaluate_residuals(model_eval, inputs_val, outputs_val_single, filename, Show)

                # Store results
                results_per_output = {
                    'model': model_eval,
                    'best_test_loss': best_test_loss,
                    'val_loss': val_loss,
                    'residuals': residuals,
                    'stop epoch': stop_epoch
                }

        else:
            mape_values = []
            mae_values = []
 
            results_per_output = {}  # Store results for each output column
            for i in range(self.output_n_features):  # Iterate over each output column
                print(f"\nTraining network for output {self.labely[i]} ({i + 1}/{self.output_n_features})...")
                # Prepare the outputs for the current column
                outputs_train_single = outputs_train[:, i].reshape(-1, 1)
                outputs_val_single = outputs_val[:, i].reshape(-1, 1)

                # Create model for this specific output column
                model = create_model(num_layers=self.model_layout[0], num_nodes=self.model_layout[1], input_size=self.input_n_features, output_size=1)
                
                # Train and evaluate this specific model
                model_eval, best_test_loss, stop_epoch = train_model(inputs_train, inputs_test, outputs_train_single, outputs_test[:, i].reshape(-1, 1), model, learning_r, epochs, stop_conv, save_pth, filepath.replace(".pth", f"_{self.labely[i]}.pth"), patience, minStop)

                val_loss = evaluate_model_val(model_eval, inputs_val, outputs_val_single) 
                residuals, mape, mae = evaluate_residuals(model_eval, inputs_val, outputs_val_single, filename.replace(".png", f"_{self.labely[i]}.png"), Show)

                # Store results for this output column
                results_per_output[f'output_{i}'] = {
                    'model': model_eval,
                    'best_test_loss': best_test_loss,
                    'val_loss': val_loss,
                    'residuals': residuals,
                    'stop epoch': stop_epoch
                }

                mape_values.append(mape)
                mae_values.append(mae)
            
            plot_error_by_quantity(mape_values, mae_values, self.labely)

            return results_per_output
        
    def search_hyperparameters(self, hyper_grid=([1, 2], [5, 10, 15], [0.005, 0.001]), log=True, DoPlot=True, 
                            log_filename="hyperparameter_log.csv", epochs=1000, filenamesave="Calibration.png", 
                            use_parallel=True, max_workers=4):
        """
        Perform grid search over hyperparameters (layers, nodes, learning rates) and optionally log and plot the results,
        with an option for parallel computation.
        
        Args:
            hyper_grid (tuple): Tuple containing lists for grid search [layers], [nodes], [learning_rates].
            log (bool, optional): Whether to log results to a CSV file. Defaults to True.
            DoPlot (bool, optional): Whether to plot the calibration results. Defaults to True.
            log_filename (str, optional): Filename for logging. Defaults to 'hyperparameter_log.csv'.
            epochs (int, optional): Training epochs. Defaults to 1000.
            filenamesave (string, optional): File name for the calibration plot. Defaults to 'Calibration.png'.
            use_parallel (bool, optional): Whether to use parallel processing. Defaults to True.
            max_workers (int, optional): Number of worker threads for parallel processing. Defaults to 4.
        
        Returns:
            best_params (dict): Best parameters found during grid search.
            best_loss (float): Lowest validation loss.
        """

        layers_list, nodes_list, learning_rate_list = hyper_grid
        best_loss = float('inf')
        best_params = None
        learning_rate_data = {lr: [] for lr in learning_rate_list} 
        
        # Initialize the log file
        if log:
            with open(log_filename, mode='w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(["Layers", "Nodes", "Learning Rate", "Validation Loss", "Training Time (s)"])
        
        # Function to evaluate a single set of hyperparameters
        def evaluate_configuration(layers, nodes, lr):
            print(f"\nTesting configuration: Layers={layers}, Nodes={nodes}, Learning Rate={lr}")
            start_time = time.time()
            try:
                model_eval, best_test_loss, val_loss, _ = self.ANN_calculation(
                    layout=[layers, nodes],
                    split_size=[80, 10, 10],
                    learning_r=lr,
                    save_pth=False,
                    epochs=epochs, 
                    stop_conv=False,
                    fix_seed = False,
                    Show=False,
                )
                end_time = time.time()
                elapsed_time = end_time - start_time

                # Log the result in the file if logging is enabled
                if log:
                    with open(log_filename, mode='a', newline='') as file:
                        writer = csv.writer(file)
                        writer.writerow([layers, nodes, lr, val_loss, elapsed_time])

                print(f"Validation loss: {val_loss:.8f}, Time: {elapsed_time:.2f} seconds")

                # Add data for plotting
                learning_rate_data[lr].append((layers, nodes, val_loss))

                # Return the result for comparison
                return (val_loss, {'layers': layers, 'nodes': nodes, 'learning_rate': lr})
            except Exception as e:
                print(f"Error occurred with configuration: Layers={layers}, Nodes={nodes}, Learning Rate={lr}. Error: {e}")
                return (float('inf'), None)
        
        # Collect all combinations of hyperparameters
        hyperparameter_combinations = list(itertools.product(layers_list, nodes_list, learning_rate_list))

        # Run evaluations in parallel or sequentially
        if use_parallel:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                results = list(executor.map(lambda hp: evaluate_configuration(*hp), hyperparameter_combinations))
        else:
            results = [evaluate_configuration(layers, nodes, lr) for layers, nodes, lr in hyperparameter_combinations]

        # Find the best result
        for val_loss, params in results:
            if params and val_loss < best_loss:
                best_loss = val_loss
                best_params = params

        #print(f"\nBest configuration: Layers={best_params['layers']}, Nodes={best_params['nodes']}, Learning Rate={best_params['learning_rate']}")
        #print(f"Best validation loss: {best_loss}")

        # Plot the calibration if DoPlot is enabled
        if DoPlot:
            self.plot_test_losses(learning_rate_data, filenamesave)

        os.remove("Plot.png")
        
        return best_params, best_loss

def create_model(num_layers, num_nodes, input_size, output_size):
        """
        Function to create a network applying a linear transformation to the incoming data: y = xA^T + b
        and considering the rectified linear unit function element-wise: ReLU(x) = (x)^+ = max(0, x)
        """
        layers = []
        for _ in range(num_layers):
            layers.append(nn.Linear(input_size, num_nodes))
            layers.append(nn.ReLU())
            input_size = num_nodes
        layers.append(nn.Linear(input_size, output_size))
        model = nn.Sequential(*layers)
        return model
    
def train_model(inputs_train, inputs_test, outputs_train, outputs_test, model, learning_rate, epochs, stop=True, doSave = True, filepath = "Network.pth", patience=5, minStop=1e-6):
    """
    Function to train the network, considering a criterion that measures the mean squared error (squared L2 norm) between
    each element in the input x and target y

    Args:
        inputs_train: training input data
        inputs_test: test input data
        outputs_train: training output data
        outputs_test: test output data
        model: defined network
        learning_rate: selected learning coefficient
        epochs: selected epochs
        stop (bool, optional): Option to stop the training if weights are stable. Defaults to True.
        patience (int, optional): Number of epochs to wait after minStop value has been reached
        minStop (float, optional): Error target value to stop the training

    Returns:
        model: trained network, ready for evaluation
        best_val_loss: MSe of the trained network 
    """

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_test_loss = float('inf')
    best_model_state = model.state_dict().copy()
    patience_counter = 0
    
    minStop = float(minStop)
    stop_epoch = epochs

    for epoch in range(epochs):
        model.train()
        outputs_pred = model(inputs_train)
        loss = criterion(outputs_pred, outputs_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            test_outputs_pred = model(inputs_test)
            test_loss = criterion(test_outputs_pred, outputs_test).item()

        if test_loss > minStop:
            best_test_loss = test_loss
            best_model_state = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            
        if stop and patience_counter >= patience:
            stop_epoch = epoch + 1
            print(f"Early stopping at epoch {stop_epoch}")
            break

        if epoch % 100 == 0 or epoch == epochs - 1:
            print(f"Epoch {epoch}: Loss = {test_loss:.10f}")

    model.load_state_dict(best_model_state)
    
    if doSave:
        torch.save(best_model_state, filepath)

    return model, best_test_loss, stop_epoch


def evaluate_model_val(model, inputs_val, outputs_val):
    """
    Function to evaluate the trained model against the validation dataset

    Args:
        model: defined network
        inputs_val: validation inputs
        outputs_val: validation outputs
    Returns:
        val_loss: validation loss in term of MSe
    """
    model.eval()
    criterion = nn.MSELoss()
    
    with torch.no_grad():
        val_outputs_pred = model(inputs_val)
        val_loss = criterion(val_outputs_pred, outputs_val).item()

    print(f"Final validation loss: {val_loss}")
    return val_loss

def evaluate_residuals(model, inputs_val, outputs_val, filename, doShow = False, batch_size = 10000):
    model.eval()
    with torch.no_grad():
        val_outputs_pred = model(inputs_val).numpy()
        val_outputs_real = outputs_val.numpy()

    residuals = val_outputs_real - val_outputs_pred
    
    # Compute errors (MAPE and MAE) in chunks if data is large
    mape = compute_mape_in_batches(val_outputs_real, val_outputs_pred, batch_size=batch_size, method='exclude')
    print(f"Final MAPE: {mape:.4f}%")
    mae = compute_mae_in_batches(val_outputs_real, val_outputs_pred, batch_size=batch_size)
    print(f"Final MAE: {mae:.4f}")

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.scatter(val_outputs_real, val_outputs_pred, color='blue', alpha=0.2)
    plt.plot([val_outputs_real.min(), val_outputs_real.max()], [val_outputs_real.min(), val_outputs_real.max()], color='red', lw=2)
    plt.title('Predictions vs Real Values')
    plt.xlabel('Real Values')
    plt.ylabel('Predicted Values')
    
    # Annotating the final error on the plot, in the bottom-right
    x_max = val_outputs_real.max()  # Use max value of real values for x coordinate
    y_min = val_outputs_pred.min()  # Use min value of predicted values for y coordinate


    plt.text(x_max, y_min, f'Final MAPE: {mape:.4f}%', fontsize=10, color='red', 
                verticalalignment='bottom', horizontalalignment='right')
    plt.text(x_max, y_min - 0.05, f'Final MAE: {mae:.4f}', fontsize=10, color='red', 
                verticalalignment='bottom', horizontalalignment='right')        
    
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.scatter(val_outputs_real, residuals, color='green', alpha=0.6)
    plt.axhline(0, color='red', lw=2)
    plt.title('Residuals vs Real Values')
    plt.xlabel('Real Values')
    plt.ylabel('Residuals')
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(filename)
    plt.show() if doShow else plt.close()

    return residuals, mape,mae

def compute_mape_in_batches(y_true, y_pred, batch_size=1, method="exclude", epsilon=1e-6):
    """
    Compute the MAPE (Mean Absolute Percentage Error) in batches for large datasets.
    Allows handling of zero values in y_true by either excluding them or adding a small epsilon.

    Args:
        y_true: real values (numpy array)
        y_pred: predicted values (numpy array)
        batch_size (int, optional): Size of the batch for MAPE calculation. Defaults to 1.
        method (str, optional): Method to handle zero values in y_true. 
                                "exclude" - Exclude zero values (original method).
                                "epsilon" - Add small epsilon to y_true (new method).
                                Defaults to "epsilon".
        epsilon (float, optional): Small value to avoid division by zero when method="epsilon". Defaults to 1e-6.

    Returns:
        mape: Mean Absolute Percentage Error
    """
    n = len(y_true)
    total_mape = 0
    num_batches = int(np.ceil(n / batch_size))
    
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, n)
        
        y_true_batch = y_true[start_idx:end_idx]
        y_pred_batch = y_pred[start_idx:end_idx]
        
        if method == "exclude":
            # Exclude zero values in y_true
            non_zero_indices = y_true_batch != 0
            if np.sum(non_zero_indices) == 0:
                continue
            batch_mape = np.mean(np.abs((y_true_batch[non_zero_indices] - y_pred_batch[non_zero_indices]) / 
                                        y_true_batch[non_zero_indices])) * 100
        
        elif method == "epsilon":
            # Add epsilon to y_true to handle zero values
            adjusted_y_true = y_true_batch + epsilon
            batch_mape = np.mean(np.abs((y_true_batch - y_pred_batch) / adjusted_y_true)) * 100
        
        else:
            raise ValueError("Invalid method. Choose 'exclude' or 'epsilon'.")
        
        total_mape += batch_mape * (end_idx - start_idx)

    # Average MAPE across all batches
    mape = total_mape / n
    return mape

def plot_error_by_quantity(mape_values, mae_values, labels):
    """
    Plot error for different quantities with their labels.

    Args:
        mape_values: List of floats containing MAPE values for each quantity.
        mae_values:  List of floats containing MAE values for each quantity.
        labels: List of labels corresponding to each quantity.
    """

    # Plotting the error values
    plt.figure(figsize=(10, 6))
    plt.bar(labels, mape_values, width=0.4, color='blue', edgecolor='black')
    plt.ylabel("MAPE (%)")

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha="right")
    
    # Add error values on top of the bars for clarity
    for i, error in enumerate(mape_values):
        plt.text(i, error + 0.5, f"{error:.2f}%", ha="center", va="bottom", fontsize=10)
    
    plt.tight_layout()
    plt.show()

        # Plotting the error values
    plt.figure(figsize=(10, 6))
    plt.bar(labels, mae_values, width=0.4, color='green', edgecolor='black')
    plt.ylabel("MAE (/)")

    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha="right")
    
    # Add error values on top of the bars for clarity
    for i, error in enumerate(mae_values):
        plt.text(i, error + 0.001, f"{error:.4f}", ha="center", va="bottom", fontsize=10)
    
    plt.tight_layout()
    plt.show()

def compute_mape_in_batches(y_true, y_pred, batch_size=1, method="exclude", epsilon=1e-6):
    """
    Compute the MAPE (Mean Absolute Percentage Error) in batches for large datasets.
    Allows handling of zero values in y_true by either excluding them or adding a small epsilon.

    Args:
        y_true: real values (numpy array)
        y_pred: predicted values (numpy array)
        batch_size (int, optional): Size of the batch for MAPE calculation. Defaults to 1.
        method (str, optional): Method to handle zero values in y_true. 
                                "exclude" - Exclude zero values (original method).
                                "epsilon" - Add small epsilon to y_true (new method).
                                Defaults to "epsilon".
        epsilon (float, optional): Small value to avoid division by zero when method="epsilon". Defaults to 1e-6.

    Returns:
        mape: Mean Absolute Percentage Error
    """
    n = len(y_true)
    total_mape = 0
    num_batches = int(np.ceil(n / batch_size))
    
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, n)
        
        y_true_batch = y_true[start_idx:end_idx]
        y_pred_batch = y_pred[start_idx:end_idx]
        
        if method == "exclude":
            # Exclude zero values in y_true
            non_zero_indices = y_true_batch != 0
            if np.sum(non_zero_indices) == 0:
                continue
            batch_mape = np.mean(np.abs((y_true_batch[non_zero_indices] - y_pred_batch[non_zero_indices]) / 
                                        y_true_batch[non_zero_indices])) * 100
        
        elif method == "epsilon":
            # Add epsilon to y_true to handle zero values
            adjusted_y_true = y_true_batch + epsilon
            batch_mape = np.mean(np.abs((y_true_batch - y_pred_batch) / adjusted_y_true)) * 100
        
        else:
            raise ValueError("Invalid method. Choose 'exclude' or 'epsilon'.")
        
        total_mape += batch_mape * (end_idx - start_idx)

    # Average MAPE across all batches
    mape = total_mape / n
    return mape

def compute_mae_in_batches(y_true, y_pred, batch_size=1):
    """
    Compute the MAE (Mean Absolute Error) in batches for large datasets.

    Args:
        y_true: real values (numpy array)
        y_pred: predicted values (numpy array)
        batch_size (int, optional): Size of the batch for MAE calculation. Defaults to 1.

    Returns:
        mae: Mean Absolute Error
    """
    n = len(y_true)
    total_mae = 0
    num_batches = int(np.ceil(n / batch_size))
    
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min((i + 1) * batch_size, n)
        
        y_true_batch = y_true[start_idx:end_idx]
        y_pred_batch = y_pred[start_idx:end_idx]
        
        # Compute MAE for the current batch
        batch_mae = np.mean(np.abs(y_true_batch - y_pred_batch))
        
        # Accumulate the weighted MAE for the batch
        total_mae += batch_mae * (end_idx - start_idx)

    # Average MAE across all batches
    mae = total_mae / n
    return mae

def save_metadata(metadata_dict, path='metadata.json'):
    # Convert any NumPy arrays in metadata to regular lists
    def convert(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.float32, np.float64, np.int32, np.int64)):
            return o.item()
        raise TypeError(f'Object of type {type(o).__name__} is not JSON serializable')
    
    with open(path, 'w') as f:
        json.dump(metadata_dict, f, indent=4, default=convert)

def load_metadata(path='metadata.json'):
    with open(path, 'r') as f:
        return json.load(f)
    
def load_full_model(filepath, input_size, output_size):
    """
    Loads a model and its associated metadata.

    Args:
        filepath (str): Path to the model .pth file.
        input_size (int): Number of input features.
        output_size (int): Number of output features.

    Returns:
        model (nn.Module): Loaded PyTorch model.
        metadata (dict): Associated metadata.
    """
    meta_path = filepath.replace(".pth", "_meta.json")
    metadata = load_metadata(meta_path)

    model = create_model(num_layers=metadata['layout'][0],
                         num_nodes=metadata['layout'][1],
                         input_size=input_size,
                         output_size=output_size)
    
    model.load_state_dict(torch.load(filepath))
    model.eval()
    return model, metadata