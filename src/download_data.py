"""Download the official NLBSE'24 issue-report-classification CSVs (pinned commit, SHA-256 verified)."""
import hashlib
import urllib.request

from data import RAW

COMMIT = "4fc95d4bf62ec3e0444a6f58ce965b3b35286b4a"  # last commit touching data/ in nlbse2024/issue-report-classification
BASE = f"https://raw.githubusercontent.com/nlbse2024/issue-report-classification/{COMMIT}/data/"
SHA256 = {
    "issues_train.csv": "18dc42a30aa33dccadb723ad3baeb164d38bff521496f985ca2791c26b8939f5",
    "issues_test.csv": "4f7d8619d4e5adbea126e548fd8c214449288f3a93bb3bc130c54cd307af7e85",
}

RAW.mkdir(parents=True, exist_ok=True)
for name, digest in SHA256.items():
    path = RAW / name
    if not path.exists():
        urllib.request.urlretrieve(BASE + name, path)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    assert got == digest, f"{name}: checksum mismatch ({got})"
    print(f"{name}: OK ({path.stat().st_size} bytes)")
