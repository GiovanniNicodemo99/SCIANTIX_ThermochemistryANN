import os
import re
import numpy as np

# Utility functions (same as before)
def load_failed_data(file_path):
    with open(file_path, 'r') as f:
        return np.array([float(line.strip()) for line in f])

def load_grid_data(file_path):
    with open(file_path, 'r') as f:
        return [eval(line.strip()) for line in f]

def load_array_data(file_path):
    data = []
    current_row = []
    with open(file_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('['):
                current_row = []
            current_row.append(line)
            if line.endswith(']'):
                full_row = " ".join(current_row)[1:-1]
                data.append(np.fromstring(full_row, sep=' '))
    return np.array(data)

# Processing functions
def process_grid_data(grid_data, failed_data):
    filtered_grid_data = [value for value, failed in zip(grid_data, failed_data) if failed == 0]
    filtered_failed_data = np.array([failed for failed in failed_data if failed == 0])
    return filtered_grid_data, filtered_failed_data

def process_array_data(array_data, failed_data):
    if len(array_data) == len(failed_data):
        return array_data[failed_data == 0]
    else:
        print("Warning: Mismatched sizes in array_data and failed_data after filtering. Skipping this file.")
        return np.array([])

# Save data functions
def save_grid_data(data, file_path):
    """Saves grid data as space-separated values without brackets."""
    with open(file_path, 'w') as f:
        for value in data:
            # Write the tuple without brackets and with space-separated values
            f.write(" ".join(f"{val:.6f}" for val in value) + "\n")

def save_array_data(data, file_path):
    with open(file_path, 'w') as f:
        for row in data:
            f.write(" ".join(f"{val:.6e}" for val in row) + "\n")

# Stacking and zero column removal functions
def stack_files(data_list):
    """Stack a list of numpy arrays vertically."""
    return np.vstack(data_list) if data_list else np.array([])

def remove_zero_columns(data, labels):
    """Remove zero columns from data and update labels accordingly."""
    zero_columns = np.where(~data.any(axis=0))[0]
    modified_data = np.delete(data, zero_columns, axis=1)
    modified_labels = np.delete(labels, zero_columns)
    return modified_data, modified_labels

# Main processing function with labels input
def process_files(input_folder, output_folder, labels):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    file_pattern = re.compile(r"(grid|failed|energies|phases)(\d+\.\d+)_MOX\.txt")
    data_dict = {'grid': {}, 'failed': {}, 'energies': {}, 'phases': {}}
    
    for filename in os.listdir(input_folder):
        match = file_pattern.match(filename)
        if match:
            category, value = match.groups()
            value = float(value)
            file_path = os.path.join(input_folder, filename)
            
            if category == 'failed':
                data_dict[category][value] = load_failed_data(file_path)
            elif category == 'grid':
                data_dict[category][value] = load_grid_data(file_path)
            elif category in ('energies', 'phases'):
                data_dict[category][value] = load_array_data(file_path)
    
    # Store stacked data
    all_grid_data, all_energies_data, all_phases_data = [], [], []
    
    for value in data_dict['failed']:
        failed_data = data_dict['failed'][value]
        
        if value in data_dict['grid']:
            processed_grid, filtered_failed_data = process_grid_data(data_dict['grid'][value], failed_data)
            if processed_grid:
                all_grid_data.extend(processed_grid)
        
        if value in data_dict['energies']:
            processed_energies = process_array_data(data_dict['energies'][value], filtered_failed_data)
            if processed_energies.size > 0:
                all_energies_data.append(processed_energies)
        
        if value in data_dict['phases']:
            processed_phases = process_array_data(data_dict['phases'][value], filtered_failed_data)
            if processed_phases.size > 0:
                all_phases_data.append(processed_phases)
    
    # Stack all data
    stacked_grid = np.array(all_grid_data)
    stacked_energies = stack_files(all_energies_data)
    stacked_phases = stack_files(all_phases_data)
    
    # Save stacked data files
    save_grid_data(stacked_grid, os.path.join(output_folder, "stacked_grid_MOX.txt"))
    save_array_data(stacked_energies, os.path.join(output_folder, "stacked_energies_MOX.txt"))
    save_array_data(stacked_phases, os.path.join(output_folder, "stacked_phases_MOX.txt"))
    
    # Remove zero columns from stacked phases and update labels, then save the modified file
    cut_phases, cut_labels = remove_zero_columns(stacked_phases, labels)
    save_array_data(cut_phases, os.path.join(output_folder, "cut_stacked_phases_MOX.txt"))
    
    # Optionally, save the modified labels
    with open(os.path.join(output_folder, "cut_labels.txt"), 'w') as f:
        for label in cut_labels:
            f.write(f"{label}\n")
