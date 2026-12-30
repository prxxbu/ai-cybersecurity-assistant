"""Evaluate the offline FAISS baseline on ten curated labeled questions."""
from pathlib import Path
import sys

# Support direct execution from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.retrieval import HashEmbedder, Retriever, load_passages

ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ("How do I prevent SQL injection in database queries?", "sql-injection"),
    ("How can I prevent XSS and cross site scripting?", "xss"),
    ("Which hashing algorithm should store passwords securely?", "passwords"),
    ("How should I protect and rotate API keys?", "secrets"),
    ("How do I recognize a phishing email?", "phishing"),
    ("Why enable MFA and multi factor authentication?", "mfa"),
    ("How should I apply security patches and software updates?", "patching"),
    ("What should I do during a suspected ransomware infection?", "ransomware"),
    ("What is good practice for disaster recovery backups?", "backups"),
    ("How do I enforce least privilege for application access?", "least-privilege"),
]


def main():
    retriever = Retriever(load_passages(ROOT / "knowledge" / "security_guides.json"), HashEmbedder(), 0.18)
    top1 = top3 = 0
    for question, target in CASES:
        ids = [m.passage.id for m in retriever.search(question, 3)]
        top1 += bool(ids and ids[0] == target)
        top3 += target in ids
        print(f"{target:18} expected | {', '.join(ids) or 'abstained'}")
    n = len(CASES)
    print(f"Demo evaluation: top-1={top1}/{n} ({top1/n:.0%}); hit@3={top3}/{n} ({top3/n:.0%})")
    # Tiny curated questions only; not an independent benchmark.
    if top3 < 9:
        raise SystemExit("Retrieval regression: fewer than 9 of 10 targets in top 3")


if __name__ == "__main__":
    main()
