import os
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
import joblib

def load_and_preprocess_data():
    print("Loading MNIST dataset (fetching from OpenML)...")
    # Using a subset for speed if necessary, but trying full first
    # fetch_openml returns data in range 0-255
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False)
    
    # Normalize to [0, 1]
    X = X.astype('float32') / 255.0
    
    # Split: 50,000 for training, 10,000 for testing (as requested)
    # Remaining 10,000 is ignored or used as validation
    X_train = X[:50000]
    y_train = y[:50000]
    X_test = X[60000:] # Last 10,000 as test
    y_test = y[60000:]

    return X_train, y_train, X_test, y_test

def build_model():
    print("Building MLP model (ANN)...")
    # Architecture: 64 -> 64 -> 32
    # Activation: ReLU
    # Solver: Adam
    # Learning Rate: 0.0001
    model = MLPClassifier(
        hidden_layer_sizes=(64, 64, 32),
        activation='relu',
        solver='adam',
        learning_rate_init=0.0001,
        batch_size=32,
        max_iter=20, # Multiple epochs
        verbose=True,
        random_state=42
    )
    return model

def train_and_evaluate():
    X_train, y_train, X_test, y_test = load_and_preprocess_data()
    model = build_model()
    
    print("\nStarting training...")
    model.fit(X_train, y_train)

    # Save training metrics (loss curve)
    history = {
        'loss': model.loss_curve_
    }
    joblib.dump(history, 'training_history.pkl')

    print("\nEvaluating model on test data...")
    y_pred = model.predict(X_test)

    # Convert y_test to integers if they are strings from fetch_openml
    y_test = y_test.astype(int)
    y_pred = y_pred.astype(int)

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred, average='weighted'),
        'recall': recall_score(y_test, y_pred, average='weighted'),
        'f1': f1_score(y_test, y_pred, average='weighted'),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist()
    }

    print("-" * 30)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print("-" * 30)

    # Save model and metrics
    joblib.dump(model, 'mnist_model.joblib')
    joblib.dump(metrics, 'metrics.pkl')
    print("Model and metrics saved successfully.")

if __name__ == "__main__":
    train_and_evaluate()
