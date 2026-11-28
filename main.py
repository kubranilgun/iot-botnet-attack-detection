import os
import time
import numpy as np
from numpy import mean, std, dstack, loadtxt
from keras.models import Sequential
from keras.layers import Dense, Flatten, Conv1D, MaxPooling1D
from keras.utils import to_categorical
from sklearn import model_selection
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

# Define the parameter values
epochs, batch_size = 10, 64
print('Number of epochs: ', epochs)
print('Batch size: ', batch_size)

# List of datasets to process
datasets = [
    'bashlite_combo', 'bashlite_junk', 'bashlite_scan', 'bashlite_tcp', 'bashlite_udp',
    'mirai_ack', 'mirai_scan', 'mirai_syn', 'mirai_udp', 'mirai_udpplain'
]


# Load the dataset directly from the 'dataset' folder
def load_dataset(datasetname):
    dataset_dir = 'dataset_ready'
    print('\nLoading ' + datasetname + ' from ' + dataset_dir + ' folder...')

    # Load input and output data directly from the dataset folder
    dataX = loadtxt(os.path.join(dataset_dir, 'x_' + datasetname + '.csv'), delimiter=',')
    datay = loadtxt(os.path.join(dataset_dir, 'y_' + datasetname + '.csv'), delimiter=',')

    # Split data into train data and test data
    trainX, testX = model_selection.train_test_split(dataX, test_size=0.10, random_state=42, shuffle=True)
    trainy, testy = model_selection.train_test_split(datay, test_size=0.10, random_state=42, shuffle=True)

    # Get 3D training data
    listtrain = list()
    listtest = list()
    listtrain.append(trainX)
    listtest.append(testX)

    trainX = dstack(listtrain)
    testX = dstack(listtest)
    print('\nAfter stacking...')
    print('trainX.shape: ', trainX.shape)
    print('testX.shape: ', testX.shape)

    # Convert output data to categorical form
    trainy = to_categorical(trainy)
    testy = to_categorical(testy)
    print('\nAfter categorizing...')
    print('trainy.shape: ', trainy.shape)
    print('testy.shape: ', testy.shape, '\n')

    return trainX, trainy, testX, testy


# Fit and evaluate a model (Returns accuracy, precision, recall, and f1-score)
def evaluate_model(trainX, trainy, testX, testy):
    n_features, n_added_dimension, n_outputs = trainX.shape[1], trainX.shape[2], trainy.shape[1]
    model = Sequential()
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(n_features, n_added_dimension)))
    model.add(Conv1D(filters=32, kernel_size=3, activation='relu'))
    model.add(MaxPooling1D(pool_size=2))
    model.add(Flatten())
    model.add(Dense(50, activation='relu'))
    model.add(Dense(n_outputs, activation='softmax'))

    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

    # Fit network
    model.fit(trainX, trainy, epochs=epochs, batch_size=batch_size, verbose=0)

    # Predict probabilities on test data
    ypred_probs = model.predict(testX, batch_size=batch_size, verbose=0)

    # Convert predictions and true labels from categorical to 1D class indices
    y_pred = np.argmax(ypred_probs, axis=1)
    y_true = np.argmax(testy, axis=1)

    # Calculate metrics
    accuracy = accuracy_score(y_true, y_pred) * 100.0
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)

    return accuracy, precision * 100.0, recall * 100.0, f1 * 100.0


# Summarize scores for all metrics
def summarize_results(scores_dict):
    for metric_name, scores in scores_dict.items():
        m, s = mean(scores), std(scores)
        print(f'Mean {metric_name}: %.2f%% (Std: %.2f)' % (m, s))


# Run an experiment
def run_experiment(repeats, datasetname):
    experiment_start_time = time.time()
    # Load data from dataset folder
    trainX, trainy, testX, testy = load_dataset(datasetname)
    print('Evaluating for ' + datasetname + '...\n')

    # Repeat experiment
    evaluation_start_time = time.time()

    accuracies = list()
    precisions = list()
    recalls = list()
    f1_scores = list()

    for r in range(repeats):
        print(f'Repeat: {r + 1}')
        acc, prec, rec, f1 = evaluate_model(trainX, trainy, testX, testy)

        print(f'Score -> Acc: {acc:.2f}%, Prec: {prec:.2f}%, Rec: {rec:.2f}%, F1: {f1:.2f}%\n')

        accuracies.append(acc)
        precisions.append(prec)
        recalls.append(rec)
        f1_scores.append(f1)

    # Summarize results
    print('Results for ' + datasetname + ':')
    scores_summary = {
        'Accuracy': accuracies,
        'Precision': precisions,
        'Recall': recalls,
        'F1-Score': f1_scores
    }
    summarize_results(scores_summary)

    print("Duration of loading data: %d seconds" % (evaluation_start_time - experiment_start_time))
    print("Duration of evaluating model: %d seconds" % (time.time() - evaluation_start_time))
    print("Duration of whole experiment: %d seconds" % (time.time() - experiment_start_time))


# Run the experiments for all datasets directly from the dataset folder
for ds in datasets:
    run_experiment(5, ds)
