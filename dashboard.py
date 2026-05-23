"""
=============================================================================
PHISHING INTELLIGENCE SYSTEM — Interactive CLI Dashboard
=============================================================================
Run: python dashboard.py
=============================================================================
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.pipeline import (
    run_full_pipeline, match_email, normalize_text,
    classify_campaign
)

# ── Try rich for pretty output, fallback to plain text ──
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.text import Text
    from rich import box
    RICH = True
    console = Console()
except ImportError:
    RICH = False

DIVIDER = "─" * 65

def pr(msg, style=""):
    if RICH:
        console.print(msg, style=style)
    else:
        print(msg)

def banner():
    title = """
╔══════════════════════════════════════════════════════════════╗
║   🛡  PHISHING / SOCIAL ENGINEERING INTELLIGENCE SYSTEM     ║
║        Campaign Fingerprinting & Email Matcher               ║
║                    Track C | NLP × ML                        ║
╚══════════════════════════════════════════════════════════════╝
    """
    pr(title, "bold cyan")

def print_eda(eda):
    pr("\n" + DIVIDER)
    pr(" 📊  DATASET OVERVIEW", "bold yellow")
    pr(DIVIDER)
    rows = [
        ("Total Emails",      str(eda["total_emails"])),
        ("Phishing",          f"{eda['phishing_count']} ({eda['phishing_pct']}%)"),
        ("Legitimate",        str(eda["legit_count"])),
        ("Avg Length (Phish)",str(eda["avg_len_phish"])),
        ("Avg Length (Legit)",str(eda["avg_len_legit"])),
        ("Avg Links (Phish)", str(eda["avg_links_phish"])),
        ("Avg Links (Legit)", str(eda["avg_links_legit"])),
        ("Urgency Flag (Phish)",f"{eda['urgency_phish_pct']}%"),
        ("Urgency Flag (Legit)",f"{eda['urgency_legit_pct']}%"),
        ("Fear Flag (Phish)",  f"{eda['fear_phish_pct']}%"),
        ("Fear Flag (Legit)",  f"{eda['fear_legit_pct']}%"),
    ]
    if RICH:
        table = Table(box=box.SIMPLE, show_header=False)
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        for r in rows:
            table.add_row(*r)
        console.print(table)
    else:
        for k, v in rows:
            print(f"  {k:<30} {v}")

    pr("\n 🏷  Campaign Distribution (Phishing Only):", "bold magenta")
    for campaign, count in sorted(eda["campaign_dist"].items(), key=lambda x: -x[1]):
        bar = "█" * min(count // 10, 40)
        pr(f"  {campaign:<25} {count:>4}  {bar}")

def print_model_results(model_results, eda):
    pr("\n" + DIVIDER)
    pr(" 🤖  MODEL RESULTS", "bold yellow")
    pr(DIVIDER)

    pr("\n  [A] Text-Only Models (TF-IDF):", "bold")
    if RICH:
        table = Table(box=box.SIMPLE)
        table.add_column("Model", style="cyan")
        table.add_column("F1 Score", style="green")
        table.add_column("Accuracy", style="green")
        for name, scores in model_results["text_only"].items():
            table.add_row(name, f"{scores['f1']:.4f}", f"{scores['accuracy']:.4f}")
        console.print(table)
    else:
        print(f"  {'Model':<30} {'F1':>8} {'Accuracy':>10}")
        for name, scores in model_results["text_only"].items():
            print(f"  {name:<30} {scores['f1']:>8.4f} {scores['accuracy']:>10.4f}")

    pr("\n  [B] Text + Metadata Models:", "bold")
    for name, scores in model_results["text_meta"].items():
        pr(f"  {name}: F1={scores['f1']:.4f}, Acc={scores['accuracy']:.4f}", "green")

    st = model_results["statistical_test"]
    pr("\n  [C] Statistical Test (5-fold CV T-test):", "bold")
    pr(f"  Text-only CV F1:     {st['cv_text_mean']:.4f}")
    pr(f"  Text+Meta CV F1:     {st['cv_meta_mean']:.4f}")
    pr(f"  T-statistic:         {st['t_stat']:.4f}")
    pr(f"  P-value:             {st['p_value']:.4f}")
    conclusion = "✅ Metadata SIGNIFICANTLY improves performance!" if st["significant"] else "ℹ️  No significant difference (metadata provides marginal gain)"
    pr(f"  Conclusion:          {conclusion}", "bold green" if st["significant"] else "bold yellow")

    ea = model_results["error_analysis"]
    pr("\n  [D] Error Analysis:", "bold")
    pr(f"  Total misclassified:  {ea['total_errors']}")
    pr(f"  False Positives (FP): {ea['false_positives']}  (legit flagged as phish)")
    pr(f"  False Negatives (FN): {ea['false_negatives']}  (phish missed)")
    pr(f"  Short email errors:   {ea['short_email_errors']}  (word_count < 15)")

def classify_new_email(email_text, state):
    """Run full classification + tactic analysis + campaign matching on a new email."""
    from src.pipeline import normalize_text, classify_campaign

    clean = normalize_text(email_text)

    # Classification
    vec = state["tfidf"].transform([clean])
    pred = state["best_model"].predict(vec)[0]
    label_str = "⚠️  PHISHING" if pred == 1 else "✅  LEGITIMATE"

    # Tactic scoring
    urgency_words = ["urgent", "immediately", "now", "asap", "action required", "expires", "deadline"]
    fear_words    = ["suspended", "blocked", "locked", "alert", "risk", "danger", "flagged"]
    trust_words   = ["bank", "account", "verify", "login", "password", "secure", "official"]
    reward_words  = ["prize", "winner", "bonus", "reward", "lottery", "congratulations"]
    action_words  = ["click", "download", "open", "submit", "confirm", "transfer"]

    def sc(words): return sum(1 for w in words if w in clean)

    tactic_scores = {
        "Urgency": sc(urgency_words),
        "Fear":    sc(fear_words),
        "Trust":   sc(trust_words),
        "Reward":  sc(reward_words),
        "Action":  sc(action_words),
    }
    total_tactic = sum(tactic_scores.values())

    # Campaign type
    campaign = classify_campaign(clean) if pred == 1 else "N/A"

    # Similarity matching
    matches = match_email(email_text, state["matcher"], top_k=3)

    return pred, label_str, tactic_scores, total_tactic, campaign, matches

def interactive_classify(state):
    pr("\n" + DIVIDER)
    pr(" 🔍  CLASSIFY A NEW EMAIL", "bold yellow")
    pr(DIVIDER)
    pr("  Paste your email text below (press Enter twice when done):", "cyan")

    lines = []
    empty_count = 0
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line == "":
            empty_count += 1
            if empty_count >= 2:
                break
        else:
            empty_count = 0
            lines.append(line)

    email_text = "\n".join(lines).strip()
    if not email_text:
        pr("  [!] No text entered.", "red")
        return

    pred, label_str, tactics, total_tactic, campaign, matches = classify_new_email(email_text, state)

    pr(f"\n  Classification:  {label_str}", "bold")
    pr(f"  Campaign Type:   {campaign}")
    pr(f"  Total Tactic Score: {total_tactic}")

    pr("\n  Social Engineering Tactics:", "bold")
    for tactic, score in tactics.items():
        bar = "▓" * score if score > 0 else "·"
        color = "red" if score > 0 else "dim"
        pr(f"    {tactic:<10} {bar} ({score})", color)

    if pred == 1:
        pr("\n  🔗  Top Similar Phishing Templates:", "bold magenta")
        for m in matches:
            sim_bar = "█" * int(m["similarity"] * 20)
            pr(f"    #{m['rank']} [{m['campaign_type']}] Similarity: {m['similarity']:.3f}")
            pr(f"       {sim_bar}")
            pr(f"       \"{m['matched_text']}\"", "dim")

def show_sample_predictions(state):
    """Show example predictions from the test set."""
    pr("\n" + DIVIDER)
    pr(" 📋  SAMPLE PREDICTIONS", "bold yellow")
    pr(DIVIDER)

    samples = [
        "URGENT: Your bank account has been suspended. Verify your login and password now to restore access at http://secure-bank.xyz",
        "Hi team, please find the meeting notes from yesterday attached. Let me know if you have questions. Best regards.",
        "Congratulations! You have won the international lottery prize of $1,000,000! Claim your reward immediately!",
        "Your invoice #8821 is overdue. Transfer $5,000 immediately to avoid legal action and account suspension.",
        "Just a reminder that the quarterly review meeting is on Friday at 2 PM. Please come prepared.",
        "URGENT CEO REQUEST: Process this confidential wire transfer of $75,000. Do not tell anyone about this transaction.",
    ]

    if RICH:
        table = Table(box=box.SIMPLE, show_header=True)
        table.add_column("#", style="dim", width=3)
        table.add_column("Email (truncated)", width=50)
        table.add_column("Prediction", width=14)
        table.add_column("Campaign", width=20)
        table.add_column("Tactic Score", width=12)

    for i, email in enumerate(samples, 1):
        pred, label_str, tactics, total, campaign, _ = classify_new_email(email, state)
        truncated = email[:55] + "..." if len(email) > 55 else email
        if RICH:
            style = "red" if pred == 1 else "green"
            table.add_row(str(i), truncated, label_str.replace("⚠️  ", "").replace("✅  ", ""),
                          campaign, str(total), style=style)
        else:
            print(f"\n  [{i}] {truncated}")
            print(f"       → {label_str} | Campaign: {campaign} | Tactic Score: {total}")

    if RICH:
        console.print(table)

def main_menu(state):
    while True:
        pr("\n" + DIVIDER)
        pr(" MAIN MENU", "bold cyan")
        pr(DIVIDER)
        pr("  [1] Dataset Overview & EDA")
        pr("  [2] Model Results & Statistical Analysis")
        pr("  [3] Sample Predictions (6 test emails)")
        pr("  [4] Classify a New Email (interactive)")
        pr("  [5] Exit")
        pr(DIVIDER)

        try:
            choice = input("  → Choose option: ").strip()
        except (EOFError, KeyboardInterrupt):
            break

        if choice == "1":
            print_eda(state["eda"])
        elif choice == "2":
            print_model_results(state["model_results"], state["eda"])
        elif choice == "3":
            show_sample_predictions(state)
        elif choice == "4":
            interactive_classify(state)
        elif choice == "5":
            pr("\n  Goodbye! 🛡", "bold cyan")
            break
        else:
            pr("  Invalid choice.", "red")

def main():
    banner()
    pr("  Initializing pipeline (first run takes ~10 seconds)...\n", "dim")

    state = run_full_pipeline(verbose=True)

    pr("\n  ✅  System ready!", "bold green")
    main_menu(state)

if __name__ == "__main__":
    main()
