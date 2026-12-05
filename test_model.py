import pandas as pd

def test_dataset_exists():
    df = pd.read_csv("set3_loan_approval.csv")
    assert not df.empty

def test_target_column():
    df = pd.read_csv("set3_loan_approval.csv")
    assert "loan_status" in df.columns

def test_target_values():
    df = pd.read_csv("set3_loan_approval.csv")
    assert set(df["loan_status"].unique()).issubset(
        {"approved", "rejected"}
    )