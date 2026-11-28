### IoT Botnet Attack Detection Using 1D CNN with the N-BaIoT Dataset

This repository contains the implementation and experimental evaluation code for a conference study focusing on the detection of IoT-based botnet attacks using one-dimensional Convolutional Neural Networks (1D CNN). The dataset and approach process network traffic to effectively classify benign and malicious behaviors. You can access the related paper [here](https://www.researchgate.net/publication/354973497_Botnet_Attack_Detection_Using_Convolutional_Neural_Networks_in_the_IoT_Environment). To run this project:

1. Download the dataset from [here](https://drive.google.com/drive/folders/1_aFPjgfkHZKNuoq6nIAEJxE5Fz8g_9XS?usp=sharing) and place the `.csv` files inside the `dataset_raw` directory.
2. Run `preprocess.py` before executing the main script. This step processes the raw data and generates the `dataset_ready` directory.
3. Run `main.py` to train and evaluate the model using the prepared files located in the `dataset_ready` directory.
