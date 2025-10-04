import pandas as pd
from sklearn.metrics import classification_report, accuracy_score
from core.classifier import classify

def main():
    path = "data/datasets/classification_test.csv"
    df = pd.read_csv(path)
    df["pred"] = df["text"].apply(classify)
    print(classification_report(df["label"], df["pred"]))
    print("Accuracy:", accuracy_score(df["label"], df["pred"]))

if __name__ == "__main__":
    main()
