# --- main.py -----
from train import train_model
from evaluate import evaluate_model

if __name__ == "__main__":
# shots_list = [0, 1, 4, 16, 64, 256]
    shots_list = [0,1]  # include 0-shot and fine-tuning shots

    for shots in shots_list:
        if shots > 0:
            print(f"\nTraining adapter fine-tuning for {shots}-shot")
            train_model(shots=shots)

        evaluate_model(mc_dropout=False, shots=shots)
        evaluate_model(mc_dropout=True, shots=shots)
