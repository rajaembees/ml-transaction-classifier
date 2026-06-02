import os, sys
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from data_generator  import generate_transactions
from eda             import run_eda
from models          import preprocess, get_classifiers, train_classifiers, save_feature_importance
from evaluation      import evaluate_all
from anomaly_detector import detect_and_score
from reporter        import generate_reports


def main():
    data_path = os.path.join("data", "transactions.csv")

    if not os.path.exists(data_path):
        print("transactions.csv not found – generating synthetic data...")
        generate_transactions(data_path)

    data = pd.read_csv(data_path, dtype={"mti": str})
    print(f"\nDataset : {data.shape[0]:,} rows x {data.shape[1]} columns")
    print(data.head(3).to_string())

    print("\n--- EDA ---")
    plot_dir = os.path.join("outputs", "plots")
    out_dir  = "outputs"
    run_eda(data, output_dir=plot_dir)

    print("\n--- Preprocessing ---")
    X, y_channel, y_mti = preprocess(data)
    feat_names = X.columns.tolist()
    print(f"Feature matrix : {X.shape[0]:,} rows x {X.shape[1]} features")

    X_train, X_test, yc_train, yc_test, ym_train, ym_test = train_test_split(
        X, y_channel, y_mti, test_size=0.20, random_state=42, stratify=y_channel
    )

    print("\n--- Channel Classification ---")
    ch_fitted = train_classifiers(get_classifiers(), X_train, yc_train)
    save_feature_importance(ch_fitted, feat_names, "Channel", plot_dir)
    ch_train, ch_test = evaluate_all(
        ch_fitted, X_train, yc_train, X_test, yc_test,
        "Channel", output_dir=out_dir, plot_dir=plot_dir
    )

    print("\n--- MTI Classification ---")
    mti_fitted = train_classifiers(get_classifiers(), X_train, ym_train)
    save_feature_importance(mti_fitted, feat_names, "MTI", plot_dir)
    mti_train, mti_test = evaluate_all(
        mti_fitted, X_train, ym_train, X_test, ym_test,
        "MTI", output_dir=out_dir, plot_dir=plot_dir
    )

    print("\n--- Anomaly Detection & Risk Scoring ---")
    results = detect_and_score(data, X, output_dir=out_dir, plot_dir=plot_dir)

    print("\n--- Generating Reports ---")
    generate_reports(
        data, results,
        ch_train, ch_test,
        mti_train, mti_test,
        plot_dir=plot_dir, output_dir=out_dir,
    )

    print("\nAll done! Check outputs/ for plots, CSVs, and reports.")


if __name__ == "__main__":
    main()
