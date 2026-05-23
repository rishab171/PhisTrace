"""
=============================================================================
PHISHING / SOCIAL ENGINEERING CAMPAIGN FINGERPRINTING & MATCHER
Full Pipeline — Phases 1-7 (Complete)
=============================================================================
Track C | Cybersecurity × NLP × ML
=============================================================================
"""

import re
import json
import warnings
import numpy as np
import pandas as pd
from collections import Counter
from scipy.stats import ttest_ind

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, f1_score, accuracy_score,
    confusion_matrix, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import chi2_contingency

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — SYNTHETIC DATA GENERATOR (replaces real CSVs for self-contained run)
# ─────────────────────────────────────────────────────────────────────────────

PHISHING_TEMPLATES = [
    # credential harvest
    "URGENT: Your account has been suspended. Please verify your login credentials immediately at http://secure-login.xyz",
    "Dear customer, we need you to verify your account password and banking information now. Click here to login.",
    "Action Required: Your password will expire in 24 hours. Reset now at http://password-reset.net or face account suspension.",
    "Your bank account has been flagged. Verify your details immediately to avoid permanent suspension.",
    "We have detected suspicious login to your account. Verify immediately or your account will be locked.",
    # payment scam
    "Invoice #45821 is overdue. Payment of $3,500 must be transferred immediately to avoid legal action.",
    "Your invoice is pending. Please process this urgent wire transfer of $12,000 to the account below.",
    "Urgent: Final reminder for invoice payment. Failure to pay will result in account suspension.",
    "Payment required: Your outstanding balance of $5,200 is overdue. Process transfer now.",
    "Please approve the attached invoice immediately. Wire funds to the designated account today.",
    # BEC impersonation
    "Hi, this is the CEO. I need you to process an urgent wire transfer confidentially. Do not tell anyone.",
    "From the desk of CFO: Confidential transaction required. Transfer $50,000 to the following account today.",
    "Executive order: Disregard normal procedures. This urgent wire is time-sensitive and must be done now.",
    "This is your director speaking. I need a confidential fund transfer completed before end of business.",
    "Urgent CEO request: Complete this wire transfer immediately. Keep this strictly confidential.",
    # lottery scam
    "Congratulations! You have won the International Lottery Prize of $1,000,000! Claim your reward now.",
    "You are a lucky winner! Collect your prize bonus of $500,000 by clicking the link below.",
    "Winner notification: Your email has been selected for a special prize reward. Claim today!",
    "You have been selected as a prize winner in our annual lottery. Collect your bonus immediately.",
    "Congratulations winner! Your reward of $250,000 is ready to claim. Act now before it expires.",
    # malware
    "Please review the attached PDF document regarding your recent transaction and respond.",
    "Important document attached. Please open the PDF attachment and complete the form inside.",
    "Your package delivery failed. See attached document for rescheduling. Download and open the attachment.",
    "Security alert: See the attached report document for details about suspicious activity on your account.",
    "Please open the attached document. This contains critical information about your account status.",
    # general phishing
    "Click here now to claim your special offer before it expires. Limited time only!",
    "You have been selected for a special promotion. Act now to receive your exclusive benefits.",
    "Your account requires immediate attention. Follow the link to resolve the issue.",
    "Important security notice: Your information needs to be updated. Click here immediately.",
    "Verify your identity now to continue using our services. Failure to do so will result in suspension.",
]

LEGIT_TEMPLATES = [
    "Hi team, please find the meeting notes from yesterday's standup attached for your review.",
    "Just following up on the project timeline we discussed last week. Let me know if you have updates.",
    "Good morning, here is the weekly newsletter for our community. Thank you for being a member.",
    "Thank you for your purchase. Your order will arrive within 3-5 business days.",
    "Reminder: The quarterly review meeting is scheduled for Friday at 2 PM in conference room B.",
    "Please complete the annual employee survey by end of the month. Your feedback is valuable.",
    "The system will undergo maintenance this weekend. Please save your work before 6 PM Friday.",
    "Attached is the budget report for Q3. Please review and share your comments by Thursday.",
    "We are excited to announce our new product launch next month. Stay tuned for more details.",
    "Your subscription has been renewed. Thank you for continuing to use our service.",
    "Here are the action items from our last meeting. Please let me know if you have any questions.",
    "Congratulations to the team on hitting our quarterly targets! Great work everyone.",
    "Your ticket has been received. Our support team will respond within 24 business hours.",
    "We wanted to share the results from the recent customer satisfaction survey with you.",
    "Please review the attached contract draft and send your feedback by next Monday.",
    "The new company policies are now live on the intranet. Please review at your earliest convenience.",
    "Your appointment is confirmed for tomorrow at 10 AM. Please bring a valid ID.",
    "Thank you for attending the webinar. Here is a link to the recording for your reference.",
    "Your annual performance review is scheduled for next Wednesday. Please come prepared.",
    "We have updated our privacy policy. Please review the changes on our website.",
]

PHISHING_SENDERS = [
    "noreply@secure-login.xyz", "support@bank-verify.net", "alert@account-service.info",
    "admin@paypal-security.com", "noreply@amazon-alerts.co", "service@account-verify.org",
    "security@bank-update.net", "billing@invoice-urgent.com", "ceo@company-wire.info",
    "prize@lottery-international.com"
]

LEGIT_SENDERS = [
    "hr@company.com", "newsletter@company.com", "noreply@amazon.com",
    "support@google.com", "team@slack.com", "noreply@github.com",
    "billing@microsoft.com", "admin@university.edu", "info@bank.com",
    "newsletter@linkedin.com"
]


def generate_synthetic_dataset(n_phishing=800, n_legit=700, seed=42):
    """Generate a realistic synthetic phishing dataset."""
    rng = np.random.default_rng(seed)
    rows = []

    for _ in range(n_phishing):
        template = rng.choice(PHISHING_TEMPLATES)
        # add slight variations
        variation = template + " " + rng.choice([
            "Act now!", "Do not delay.", "Time is running out.",
            "Your response is required.", "Respond immediately.", ""
        ])
        sender = rng.choice(PHISHING_SENDERS)
        rows.append({
            "email_text": variation,
            "label": 1,
            "source": "phishing_corpus",
            "sender_raw": sender,
        })

    for _ in range(n_legit):
        template = rng.choice(LEGIT_TEMPLATES)
        variation = template + " " + rng.choice([
            "Best regards.", "Thanks!", "Kind regards.", "Cheers.", ""
        ])
        sender = rng.choice(LEGIT_SENDERS)
        rows.append({
            "email_text": variation,
            "label": 0,
            "source": "enron_legit",
            "sender_raw": sender,
        })

    df = pd.DataFrame(rows).sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — DATA CLEANING & PREPROCESSING
# ─────────────────────────────────────────────────────────────────────────────

def normalize_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+", " URL ", text)
    text = re.sub(r"\S+@\S+", " EMAIL ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def extract_domain(email):
    if email and email != "unknown":
        parts = email.split("@")
        if len(parts) == 2:
            return parts[1].lower()
    return "unknown"

def count_links(text):
    return len(re.findall(r"http\S+", text))

def clean_and_engineer(df):
    """Full preprocessing + feature engineering pipeline."""
    print("  [Preprocessing] Cleaning text...")
    df = df.copy()
    df["email_text"] = df["email_text"].fillna("").astype(str)
    df = df[df["email_text"].str.strip() != ""].copy()
    df = df.drop_duplicates(subset=["email_text"]).reset_index(drop=True)

    # raw features before cleaning
    df["link_count"] = df["email_text"].apply(count_links)
    df["email_length"] = df["email_text"].apply(len)
    df["word_count"] = df["email_text"].apply(lambda x: len(x.split()))

    # text normalization
    df["clean_text"] = df["email_text"].apply(normalize_text)

    # sender/domain
    df["sender"] = df.get("sender_raw", pd.Series(["unknown"] * len(df)))
    df["domain"] = df["sender"].apply(extract_domain)

    print("  [Feature Eng] Extracting tactic features...")

    # Tactic scoring (all 5 dimensions)
    urgency_words = ["urgent", "immediately", "now", "asap", "action required",
                     "expires", "deadline", "act now", "time is running out"]
    fear_words = ["suspended", "blocked", "locked", "alert", "risk", "danger",
                  "unauthorized", "fraud", "compromised", "flagged", "illegal"]
    trust_words = ["bank", "account", "verify", "login", "password", "secure",
                   "paypal", "amazon", "customer", "official"]
    reward_words = ["prize", "winner", "bonus", "reward", "lottery", "congratulations",
                    "selected", "free", "lucky", "claim"]
    action_words = ["click", "download", "open", "submit", "confirm", "complete",
                    "provide", "update", "transfer", "send", "respond"]

    def score(text, words):
        return sum(1 for w in words if w in text.lower())

    df["urgency_flag"] = df["clean_text"].apply(lambda x: int(score(x, urgency_words) > 0))
    df["urgency_score"] = df["clean_text"].apply(lambda x: score(x, urgency_words))
    df["fear_flag"] = df["clean_text"].apply(lambda x: int(score(x, fear_words) > 0))
    df["fear_score"] = df["clean_text"].apply(lambda x: score(x, fear_words))
    df["trust_flag"] = df["clean_text"].apply(lambda x: int(score(x, trust_words) > 0))
    df["trust_score"] = df["clean_text"].apply(lambda x: score(x, trust_words))
    df["reward_flag"] = df["clean_text"].apply(lambda x: int(score(x, reward_words) > 0))
    df["reward_score"] = df["clean_text"].apply(lambda x: score(x, reward_words))
    df["action_score"] = df["clean_text"].apply(lambda x: score(x, action_words))

    # composite tactic score
    df["tactic_score"] = (df["urgency_score"] + df["fear_score"] +
                          df["trust_score"] + df["reward_score"] + df["action_score"])

    return df


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — WEAK CAMPAIGN LABELING
# ─────────────────────────────────────────────────────────────────────────────

CAMPAIGN_RULES = {
    "credential_harvest": ["verify", "login", "password", "credentials", "account suspended", "reset"],
    "payment_scam":       ["invoice", "payment", "transfer", "wire", "overdue", "billing"],
    "bec_impersonation":  ["ceo", "cfo", "urgent wire", "confidential", "executive", "director"],
    "lottery_scam":       ["winner", "prize", "lottery", "bonus", "reward", "congratulations"],
    "malware_delivery":   ["attachment", "pdf", "document", "download", "open the file", "attached"],
}

def classify_campaign(text):
    text = text.lower()
    for campaign, keywords in CAMPAIGN_RULES.items():
        if any(k in text for k in keywords):
            return campaign
    return "general_phishing"

def apply_campaign_labels(df):
    print("  [Campaign] Applying weak campaign labels...")
    df = df.copy()
    # Only label phishing emails
    df["campaign_type_weak"] = df.apply(
        lambda row: classify_campaign(row["clean_text"]) if row["label"] == 1 else "legitimate",
        axis=1
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 — MODELING
# ─────────────────────────────────────────────────────────────────────────────

def run_modeling(df):
    """Train models, compare text-only vs text+metadata, return results."""
    print("  [Modeling] Training classifiers...")
    results = {}

    # ── Experiment A: Text Only (TF-IDF) ──
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)
    X_text = tfidf.fit_transform(df["clean_text"])
    y = df["label"].values

    X_tr, X_te, y_tr, y_te = train_test_split(X_text, y, test_size=0.2,
                                               stratify=y, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=1.0),
        "Linear SVM":          LinearSVC(max_iter=2000, C=1.0),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
    }

    text_scores = {}
    best_model_name = None
    best_f1 = 0
    best_model_obj = None

    for name, clf in models.items():
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        f1 = f1_score(y_te, preds)
        acc = accuracy_score(y_te, preds)
        text_scores[name] = {"f1": f1, "accuracy": acc, "preds": preds}
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_obj = clf
        print(f"    {name}: F1={f1:.4f}, Acc={acc:.4f}")

    results["text_only"] = text_scores
    results["best_model_name"] = best_model_name
    results["y_te"] = y_te
    results["tfidf"] = tfidf
    results["best_clf"] = best_model_obj

    # ── Experiment B: Text + Metadata ──
    print("  [Modeling] Text + Metadata experiment...")
    import scipy.sparse as sp

    meta_cols = ["email_length", "word_count", "link_count",
                 "urgency_score", "fear_score", "trust_score",
                 "reward_score", "action_score", "tactic_score"]
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_meta = scaler.fit_transform(df[meta_cols].fillna(0).values)
    X_meta_sparse = sp.csr_matrix(X_meta)
    X_combined = sp.hstack([X_text, X_meta_sparse])

    X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_combined, y, test_size=0.2,
                                                    stratify=y, random_state=42)
    lr_combined = LogisticRegression(max_iter=1000)
    lr_combined.fit(X_tr2, y_tr2)
    preds2 = lr_combined.predict(X_te2)
    f1_combined = f1_score(y_te2, preds2)
    acc_combined = accuracy_score(y_te2, preds2)

    results["text_meta"] = {"Logistic Regression (Text+Meta)": {
        "f1": f1_combined, "accuracy": acc_combined, "preds": preds2
    }}
    results["y_te2"] = y_te2
    print(f"    LR (Text+Meta): F1={f1_combined:.4f}, Acc={acc_combined:.4f}")

    # ── Statistical Test ──
    lr_text = models["Logistic Regression"]
    cv_text = cross_val_score(lr_text, X_text, y, cv=5, scoring="f1")
    cv_meta = cross_val_score(lr_combined, X_combined, y, cv=5, scoring="f1")
    t_stat, p_val = ttest_ind(cv_text, cv_meta)

    results["statistical_test"] = {
        "cv_text_mean": cv_text.mean(),
        "cv_meta_mean": cv_meta.mean(),
        "t_stat": t_stat,
        "p_value": p_val,
        "significant": p_val < 0.05
    }
    print(f"  [Stats] T-test p-value={p_val:.4f} — "
          f"{'Significant' if p_val < 0.05 else 'Not significant'} difference")

    # ── Error Analysis ──
    best_clf_text = models[best_model_name]
    all_preds = best_clf_text.predict(X_text)
    df = df.copy()
    df["predicted"] = all_preds
    df["correct"] = (df["predicted"] == df["label"]).astype(int)
    misclassified = df[df["correct"] == 0].copy()
    results["error_analysis"] = {
        "total_errors": len(misclassified),
        "false_positives": int(((df["predicted"] == 1) & (df["label"] == 0)).sum()),
        "false_negatives": int(((df["predicted"] == 0) & (df["label"] == 1)).sum()),
        "short_email_errors": int(((misclassified["word_count"] < 15) & (misclassified["correct"] == 0)).sum()),
    }
    results["df_with_preds"] = df

    return results


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5 — CAMPAIGN SIMILARITY MATCHER (USP)
# ─────────────────────────────────────────────────────────────────────────────

def build_campaign_matcher(df):
    """Build TF-IDF index over phishing corpus for similarity matching."""
    print("  [Matcher] Building phishing similarity index...")
    phishing_df = df[df["label"] == 1].reset_index(drop=True)

    matcher_tfidf = TfidfVectorizer(max_features=3000, ngram_range=(1, 2), sublinear_tf=True)
    phishing_vectors = matcher_tfidf.fit_transform(phishing_df["clean_text"])

    return {
        "tfidf": matcher_tfidf,
        "vectors": phishing_vectors,
        "corpus_df": phishing_df,
    }


def match_email(email_text, matcher, top_k=3):
    """Match a new email against the phishing corpus."""
    clean = normalize_text(email_text)
    vec = matcher["tfidf"].transform([clean])
    sims = cosine_similarity(vec, matcher["vectors"]).flatten()
    top_k_idx = sims.argsort()[::-1][:top_k]

    matches = []
    for idx in top_k_idx:
        matches.append({
            "rank": len(matches) + 1,
            "similarity": float(sims[idx]),
            "campaign_type": matcher["corpus_df"].iloc[idx]["campaign_type_weak"],
            "matched_text": matcher["corpus_df"].iloc[idx]["email_text"][:120] + "...",
        })
    return matches


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 6 — EDA SUMMARY STATS
# ─────────────────────────────────────────────────────────────────────────────

def eda_summary(df):
    """Return key EDA statistics for display."""
    phish = df[df["label"] == 1]
    legit = df[df["label"] == 0]

    return {
        "total_emails": len(df),
        "phishing_count": int(df["label"].sum()),
        "legit_count": int((df["label"] == 0).sum()),
        "phishing_pct": round(df["label"].mean() * 100, 1),
        "avg_len_phish": round(phish["email_length"].mean(), 1),
        "avg_len_legit": round(legit["email_length"].mean(), 1),
        "avg_links_phish": round(phish["link_count"].mean(), 2),
        "avg_links_legit": round(legit["link_count"].mean(), 2),
        "urgency_phish_pct": round(phish["urgency_flag"].mean() * 100, 1),
        "urgency_legit_pct": round(legit["urgency_flag"].mean() * 100, 1),
        "fear_phish_pct": round(phish["fear_flag"].mean() * 100, 1),
        "fear_legit_pct": round(legit["fear_flag"].mean() * 100, 1),
        "campaign_dist": df[df["label"] == 1]["campaign_type_weak"].value_counts().to_dict(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# MASTER RUN FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def run_full_pipeline(verbose=True):
    if verbose:
        print("\n" + "=" * 65)
        print(" PHISHING INTELLIGENCE SYSTEM — Full Pipeline")
        print("=" * 65)

    print("\n[Phase 1] Generating synthetic dataset...")
    df_raw = generate_synthetic_dataset(n_phishing=800, n_legit=700)

    print("\n[Phase 2] Cleaning & Feature Engineering...")
    df = clean_and_engineer(df_raw)

    print("\n[Phase 3] Weak Campaign Labeling...")
    df = apply_campaign_labels(df)

    print("\n[Phase 4] EDA Summary...")
    eda = eda_summary(df)

    print("\n[Phase 5] Modeling & Experiments...")
    model_results = run_modeling(df)

    print("\n[Phase 6] Building Similarity Matcher...")
    matcher = build_campaign_matcher(model_results["df_with_preds"])

    print("\n[✓] Pipeline complete.\n")

    return {
        "df": model_results["df_with_preds"],
        "eda": eda,
        "model_results": model_results,
        "matcher": matcher,
        "tfidf": model_results["tfidf"],
        "best_model": model_results["best_clf"],
        "best_model_name": model_results["best_model_name"],
    }


if __name__ == "__main__":
    state = run_full_pipeline()
    print("Best model:", state["best_model_name"])
    print("EDA:", json.dumps(state["eda"], indent=2))
