import os
import numpy as np
from numpy import loadtxt, savetxt


def prepare_and_save_datasets():
    raw_dir = 'dataset_raw'
    ready_dir = 'dataset_ready'

    # List of attack datasets to process
    datasets = [
        'bashlite_combo', 'bashlite_junk', 'bashlite_scan', 'bashlite_tcp', 'bashlite_udp',
        'mirai_ack', 'mirai_scan', 'mirai_syn', 'mirai_udp', 'mirai_udpplain'
    ]

    # Create the dataset_ready directory if it does not exist, or overwrite if it does
    if not os.path.exists(ready_dir):
        os.makedirs(ready_dir)
        print(f"Directory '{ready_dir}' created.")
    else:
        print(f"Directory '{ready_dir}' already exists. Existing files will be overwritten.")

    print(f"Loading '{raw_dir}/benign_traffic.csv'...")
    # Load benign data (skipping header row) and assign label 0
    benign_data = loadtxt(os.path.join(raw_dir, 'benign_traffic.csv'), delimiter=',', skiprows=1)
    benign_labels = np.zeros(len(benign_data))

    for datasetname in datasets:
        x_out_path = os.path.join(ready_dir, f'x_{datasetname}.csv')
        y_out_path = os.path.join(ready_dir, f'y_{datasetname}.csv')

        print(f"Processing '{datasetname}' and writing to '{ready_dir}'...")

        # Load attack data (skipping header row) and assign label 1
        attack_data = loadtxt(os.path.join(raw_dir, f'{datasetname}.csv'), delimiter=',', skiprows=1)
        attack_labels = np.ones(len(attack_data))

        # Combine benign and attack data vertically
        dataX = np.vstack((benign_data, attack_data))
        datay = np.concatenate((benign_labels, attack_labels))

        # Save ready-to-use x and y files to disk
        savetxt(x_out_path, dataX, delimiter=',')
        savetxt(y_out_path, datay, delimiter=',', fmt='%d')

    print("All datasets have been successfully prepared and saved to 'dataset_ready'.")


# Run the dataset preparation function
prepare_and_save_datasets()
