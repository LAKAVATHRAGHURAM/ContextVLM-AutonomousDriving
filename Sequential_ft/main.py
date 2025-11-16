# main.py
from train import train_model
from evaluate import evaluate_model

if __name__ == "__main__":
    print("Training VQA model...")
    train_model()

    print("\nEvaluating model...")
    evaluate_model()
