#--main.py--
from train import train_model
from evaluate import evaluate_model

if __name__ == "__main__":
    #shots_list = [0, 1, 4, 16, 64, 256]
    shots_list = [1]

    for shots in shots_list:
        print(f"\n================ Evaluating for {shots}-shot ================\n")

        # 1. Progressive Prompt only
        evaluate_model(shots=shots, use_adapter=False, use_mc_dropout=False)

        # 2. Progressive Prompt + Adapter
        if shots > 0:
            train_model(shots=shots)
            evaluate_model(shots=shots, use_adapter=True, use_mc_dropout=False)

        # 3. Progressive Prompt + MC Dropout
        evaluate_model(shots=shots, use_adapter=False, use_mc_dropout=True)

        # 4. Progressive Prompt + Adapter + MC Dropout
        if shots > 0:
            evaluate_model(shots=shots, use_adapter=True, use_mc_dropout=True)
