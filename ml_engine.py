"""LexiScan NLP Contract Clause Risk Engine.

Implements TF-IDF vectorization, Multinomial Naive Bayes classification
with Laplace smoothing, and token-level log-likelihood risk attribution.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple


TRAINING_CLAUSES: List[Tuple[str, str]] = [
    # High risk
    ("Vendor shall have unlimited liability for all indirect consequential and punitive damages without cap.", "HIGH"),
    ("Company may terminate this agreement immediately without notice and retain all prepaid fees.", "HIGH"),
    ("All intellectual property created prior to or during engagement transfers perpetually and irrevocably.", "HIGH"),
    ("Agreement renews automatically for successive three year terms unless cancelled ninety days prior.", "HIGH"),
    ("Customer waives all rights to jury trial and agrees to unilateral binding arbitration.", "HIGH"),
    ("Provider may modify pricing and terms at any time at its sole discretion without consent.", "HIGH"),
    ("Recipient shall indemnify harmless against any third party claims without monetary limit.", "HIGH"),
    # Medium risk
    ("Confidentiality obligations survive termination for a period of five years.", "MEDIUM"),
    ("Either party may assign this agreement to an affiliate upon thirty days written notice.", "MEDIUM"),
    ("Disputes shall be governed by the laws of Delaware without regard to conflict principles.", "MEDIUM"),
    ("Payment is due within forty five days of invoice date with late fee of one percent.", "MEDIUM"),
    ("Liability is capped at twelve months of fees paid under the applicable order form.", "MEDIUM"),
    ("Force majeure excuses performance delays caused by events beyond reasonable control.", "MEDIUM"),
    # Low risk
    ("Mutual non disclosure protects proprietary information shared solely for evaluation purposes.", "LOW"),
    ("Either party may terminate for convenience with thirty days prior written notice and prorated refund.", "LOW"),
    ("Each party retains all right title and interest in its pre existing intellectual property.", "LOW"),
    ("Invoices are payable net thirty days via standard electronic transfer without penalty.", "LOW"),
    ("Support includes twenty four seven response for critical production incidents with SLA credits.", "LOW"),
    ("Personal data shall be processed strictly in accordance with applicable privacy regulations.", "LOW"),
]

SAMPLE_CONTRACTS = {
    "saas_msa": (
        "1. Payment: Invoices are payable net thirty days via standard electronic transfer.\n"
        "2. Liability: Vendor shall have unlimited liability for all consequential damages without cap.\n"
        "3. Renewal: Agreement renews automatically for successive three year terms unless cancelled ninety days prior.\n"
        "4. IP Rights: Each party retains all right title and interest in its pre existing intellectual property.\n"
        "5. Termination: Company may terminate this agreement immediately without notice and retain all prepaid fees."
    ),
    "mutual_nda": (
        "1. Purpose: Mutual non disclosure protects proprietary information shared solely for evaluation purposes.\n"
        "2. Term: Confidentiality obligations survive termination for a period of five years.\n"
        "3. IP Ownership: Each party retains all right title and interest in its pre existing intellectual property.\n"
        "4. Governing Law: Disputes shall be governed by the laws of Delaware."
    ),
}

TOKEN_RE = re.compile(r"[a-z]{2,}")


def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.lower())


class ContractRiskClassifier:
    """Multinomial Naive Bayes + TF-IDF weighted clause risk classifier."""

    def __init__(self) -> None:
        self.class_counts: Counter[str] = Counter()
        self.token_counts: Dict[str, Counter[str]] = defaultdict(Counter)
        self.total_tokens: Dict[str, int] = defaultdict(int)
        self.vocab: set[str] = set()
        self.idf: Dict[str, float] = {}
        self._fit(TRAINING_CLAUSES)

    def _fit(self, dataset: List[Tuple[str, str]]) -> None:
        doc_freq: Counter[str] = Counter()
        for text, label in dataset:
            self.class_counts[label] += 1
            tokens = tokenize(text)
            for tok in set(tokens):
                doc_freq[tok] += 1
            for tok in tokens:
                self.token_counts[label][tok] += 1
                self.total_tokens[label] += 1
                self.vocab.add(tok)

        n_docs = len(dataset)
        for tok in self.vocab:
            self.idf[tok] = math.log((1 + n_docs) / (1 + doc_freq[tok])) + 1.0

    def analyze_clause(self, clause: str) -> Dict[str, object]:
        tokens = tokenize(clause)
        total_docs = sum(self.class_counts.values())
        vocab_size = max(len(self.vocab), 1)
        log_probs: Dict[str, float] = {}

        for label, count in self.class_counts.items():
            lp = math.log(count / total_docs)
            denom = self.total_tokens[label] + vocab_size
            for tok in tokens:
                tf_weight = self.idf.get(tok, 1.0)
                tok_prob = (self.token_counts[label][tok] + 1.0) / denom
                lp += tf_weight * math.log(tok_prob)
            log_probs[label] = lp

        max_lp = max(log_probs.values())
        exp_probs = {k: math.exp(v - max_lp) for k, v in log_probs.items()}
        z = sum(exp_probs.values())
        probs = {k: round(v / z, 4) for k, v in exp_probs.items()}
        predicted = max(probs.items(), key=lambda x: x[1])[0]

        # Token-level risk attribution (log-odds HIGH vs LOW)
        risk_drivers = []
        high_denom = self.total_tokens["HIGH"] + vocab_size
        low_denom = self.total_tokens["LOW"] + vocab_size
        for tok in sorted(set(tokens)):
            p_high = (self.token_counts["HIGH"][tok] + 1.0) / high_denom
            p_low = (self.token_counts["LOW"][tok] + 1.0) / low_denom
            odds = math.log(p_high / p_low) * self.idf.get(tok, 1.0)
            if odds > 0.35:
                risk_drivers.append((tok, round(odds, 3)))
        risk_drivers.sort(key=lambda x: x[1], reverse=True)

        return {
            "clause": clause.strip(),
            "risk_level": predicted,
            "probabilities": probs,
            "risk_drivers": [t for t, _ in risk_drivers[:5]],
        }

    def analyze_contract(self, text: str) -> Dict[str, object]:
        lines = [ln.strip() for ln in re.split(r"\n+|(?<=[.!?])\s+(?=\d+\.)", text) if ln.strip()]
        clauses = [self.analyze_clause(ln) for ln in lines]
        if not clauses:
            return {"clauses": [], "overall_score": 0, "overall_risk": "LOW"}

        weights = {"HIGH": 1.0, "MEDIUM": 0.45, "LOW": 0.1}
        score = round(
            sum(weights[c["risk_level"]] for c in clauses) / len(clauses) * 100, 1
        )
        overall = "HIGH" if score >= 55 else "MEDIUM" if score >= 30 else "LOW"
        return {
            "clauses": clauses,
            "overall_score": score,
            "overall_risk": overall,
            "clause_count": len(clauses),
        }
