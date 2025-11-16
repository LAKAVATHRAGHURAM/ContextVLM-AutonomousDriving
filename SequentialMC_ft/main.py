# -- main.py---
from train import train_model
from evaluate import evaluate_model

if __name__ == "__main__":
    print("Training VQA model...")
    train_model()

    print("\nEvaluating model without MC Dropout...")
    evaluate_model(mc_dropout=False)

    print("\nEvaluating model with MC Dropout...")
    evaluate_model(mc_dropout=True, mc_iterations=20)
