from generate_data import generate_dataset
from preprocessing import load_and_preprocess


def test_generator_is_deterministic():
    a, b = generate_dataset(500), generate_dataset(500)
    assert a.equals(b)
    assert set(a["label"]) == {"Benign", "DDoS", "Malware", "Intrusion"}


def test_smote_changes_only_the_training_split(tmp_path):
    csv = tmp_path / "dns.csv"
    generate_dataset(3000).to_csv(csv, index=False)
    data = load_and_preprocess(csv)
    assert data["y_train"].value_counts().nunique() == 1
    assert len(data["X_test"]) == 900
    assert data["y_test"].value_counts().nunique() > 1
    assert not data["X_test"].isna().any().any()
