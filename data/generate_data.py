"""
Synthetic DNS Traffic Dataset Generator
----------------------------------------
Generates a labeled DNS traffic dataset with realistic statistical structure
for three attack classes (Malware, Intrusion, DDoS) plus Benign traffic.

This dataset is SYNTHETIC. It is designed to mirror the feature space and
class-imbalance characteristics typically reported in DNS threat-detection
literature (packet length distributions, protocol mix, query entropy,
anomaly scoring, device/session metadata) so that the modeling pipeline
can be honestly developed, tested, and evaluated end-to-end without
depending on a restricted-access dataset.

Author: Sabit Md Asad (project pipeline authored with Claude)
"""

from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 40000

CLASS_DISTRIBUTION = {
    "Benign": 0.70,
    "DDoS": 0.135,
    "Malware": 0.105,
    "Intrusion": 0.06,
}

PROTOCOLS = ["TCP", "UDP", "ICMP"]
TRAFFIC_TYPES = ["DNS", "HTTP", "FTP"]
DEVICE_TYPES = ["Workstation", "Server", "Mobile", "IoT"]


def generate_dataset(n_samples: int = N_SAMPLES, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    labels = rng.choice(
        list(CLASS_DISTRIBUTION.keys()),
        size=n_samples,
        p=list(CLASS_DISTRIBUTION.values()),
    )

    n = n_samples
    df = pd.DataFrame({"label": labels})

    # --- Packet length: attack classes have distinct distributions ---
    packet_length = np.zeros(n)
    packet_length[df.label == "Benign"] = rng.normal(300, 80, (df.label == "Benign").sum())
    packet_length[df.label == "DDoS"] = rng.normal(64, 20, (df.label == "DDoS").sum())  # small flood packets
    packet_length[df.label == "Malware"] = rng.normal(512, 150, (df.label == "Malware").sum())  # payload-heavy
    packet_length[df.label == "Intrusion"] = rng.normal(220, 100, (df.label == "Intrusion").sum())
    df["packet_length"] = np.clip(packet_length, 20, 1500)

    # --- Query entropy: DGA/malware domains have higher entropy ---
    entropy = np.zeros(n)
    entropy[df.label == "Benign"] = rng.normal(2.8, 0.4, (df.label == "Benign").sum())
    entropy[df.label == "DDoS"] = rng.normal(3.0, 0.5, (df.label == "DDoS").sum())
    entropy[df.label == "Malware"] = rng.normal(4.3, 0.5, (df.label == "Malware").sum())  # DGA-like domains
    entropy[df.label == "Intrusion"] = rng.normal(3.4, 0.6, (df.label == "Intrusion").sum())
    df["domain_entropy"] = np.clip(entropy, 0, 6)

    # --- Query rate (queries/sec from source): DDoS spikes ---
    query_rate = np.zeros(n)
    query_rate[df.label == "Benign"] = rng.gamma(2, 1.2, (df.label == "Benign").sum())
    query_rate[df.label == "DDoS"] = rng.gamma(8, 15, (df.label == "DDoS").sum())  # flood
    query_rate[df.label == "Malware"] = rng.gamma(3, 2.5, (df.label == "Malware").sum())  # beaconing
    query_rate[df.label == "Intrusion"] = rng.gamma(4, 3.0, (df.label == "Intrusion").sum())
    df["query_rate_per_sec"] = np.clip(query_rate, 0, 500)

    # --- TTL value (attackers often use unusually low/high TTLs) ---
    ttl = np.zeros(n)
    ttl[df.label == "Benign"] = rng.normal(128, 15, (df.label == "Benign").sum())
    ttl[df.label == "DDoS"] = rng.normal(64, 30, (df.label == "DDoS").sum())
    ttl[df.label == "Malware"] = rng.normal(50, 25, (df.label == "Malware").sum())
    ttl[df.label == "Intrusion"] = rng.normal(100, 40, (df.label == "Intrusion").sum())
    df["ttl"] = np.clip(ttl, 1, 255)

    # --- Subdomain count (tunneling / exfiltration signal) ---
    subdomain_count = np.zeros(n, dtype=int)
    subdomain_count[df.label == "Benign"] = rng.poisson(1.2, (df.label == "Benign").sum())
    subdomain_count[df.label == "DDoS"] = rng.poisson(1.0, (df.label == "DDoS").sum())
    subdomain_count[df.label == "Malware"] = rng.poisson(4.5, (df.label == "Malware").sum())  # tunneling
    subdomain_count[df.label == "Intrusion"] = rng.poisson(2.3, (df.label == "Intrusion").sum())
    df["subdomain_count"] = subdomain_count

    # --- Response code anomaly rate (NXDOMAIN ratio) ---
    nxdomain_ratio = np.zeros(n)
    nxdomain_ratio[df.label == "Benign"] = rng.beta(1, 20, (df.label == "Benign").sum())
    nxdomain_ratio[df.label == "DDoS"] = rng.beta(2, 8, (df.label == "DDoS").sum())
    nxdomain_ratio[df.label == "Malware"] = rng.beta(5, 5, (df.label == "Malware").sum())  # DGA misses
    nxdomain_ratio[df.label == "Intrusion"] = rng.beta(2, 10, (df.label == "Intrusion").sum())
    df["nxdomain_ratio"] = np.clip(nxdomain_ratio, 0, 1)

    # --- Session duration (seconds) ---
    session_duration = np.zeros(n)
    session_duration[df.label == "Benign"] = rng.exponential(45, (df.label == "Benign").sum())
    session_duration[df.label == "DDoS"] = rng.exponential(8, (df.label == "DDoS").sum())
    session_duration[df.label == "Malware"] = rng.exponential(120, (df.label == "Malware").sum())
    session_duration[df.label == "Intrusion"] = rng.exponential(60, (df.label == "Intrusion").sum())
    df["session_duration_sec"] = np.clip(session_duration, 0.1, 3600)

    # --- Categorical features ---
    protocol_probs = {
        "Benign": [0.5, 0.45, 0.05],
        "DDoS": [0.2, 0.6, 0.2],
        "Malware": [0.55, 0.4, 0.05],
        "Intrusion": [0.45, 0.45, 0.1],
    }
    df["protocol"] = [
        rng.choice(PROTOCOLS, p=protocol_probs[lbl]) for lbl in df.label
    ]
    df["traffic_type"] = rng.choice(TRAFFIC_TYPES, size=n, p=[0.5, 0.3, 0.2])
    df["device_type"] = rng.choice(DEVICE_TYPES, size=n, p=[0.35, 0.25, 0.25, 0.15])

    # --- Anomaly score (simulated upstream heuristic engine, noisy but informative) ---
    base_anomaly = {
        "Benign": 0.15,
        "DDoS": 0.75,
        "Malware": 0.70,
        "Intrusion": 0.60,
    }
    df["anomaly_score"] = np.clip(
        [base_anomaly[lbl] + rng.normal(0, 0.15) for lbl in df.label], 0, 1
    )

    # Introduce missing values to mimic real-world data quality issues
    for col in ["anomaly_score", "nxdomain_ratio", "device_type"]:
        mask = rng.random(n) < 0.05
        df.loc[mask, col] = np.nan

    # Shuffle rows
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    df = generate_dataset()
    out_path = Path(__file__).resolve().parents[1] / "data" / "dns_traffic.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} rows -> {out_path}")
    print(df["label"].value_counts(normalize=True))
