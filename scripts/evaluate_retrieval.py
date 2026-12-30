"""Evaluate the offline FAISS baseline on ten curated labeled questions."""
import argparse
import json
from pathlib import Path
import sys

# Support direct execution from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.evaluation import summarize_rankings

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
    from app.retrieval import HashEmbedder, Retriever, load_passages

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Emit machine-readable evaluation")
    args = parser.parse_args()
    retriever = Retriever(load_passages(ROOT / "knowledge" / "security_guides.json"), HashEmbedder(), 0.18)
    rankings = []
    for question, target in CASES:
        ids = [m.passage.id for m in retriever.search(question, 3)]
        rankings.append((target, ids))
        if not args.json:
            print(f"{target:18} expected | {', '.join(ids) or 'abstained'}")
    report = summarize_rankings(rankings)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        n = report["queries"]
        print(f"Top-1={report['top1_hits']}/{n}; hit@3={report['top3_hits']}/{n}; "
              f"MRR={report['mean_reciprocal_rank']:.3f}; abstentions={report['abstentions']}")
    if report["top3_hits"] < 9:
        raise SystemExit("Retrieval regression: fewer than 9 of 10 targets in top 3")


if __name__ == "__main__":
    main()
