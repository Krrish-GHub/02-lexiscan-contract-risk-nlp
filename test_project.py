"""Tests for LexiScan Contract Risk NLP Analyzer."""

import unittest

from ml_engine import ContractRiskClassifier, SAMPLE_CONTRACTS


class TestLexiScan(unittest.TestCase):
    def test_high_vs_low_risk_clauses(self) -> None:
        clf = ContractRiskClassifier()
        high = clf.analyze_clause(
            "Vendor shall have unlimited liability for consequential damages without cap."
        )
        low = clf.analyze_clause(
            "Each party retains its pre existing intellectual property and net thirty days payment."
        )
        self.assertEqual(high["risk_level"], "HIGH")
        self.assertEqual(low["risk_level"], "LOW")

    def test_contract_analysis_scores_msa_higher_than_nda(self) -> None:
        clf = ContractRiskClassifier()
        msa = clf.analyze_contract(SAMPLE_CONTRACTS["saas_msa"])
        nda = clf.analyze_contract(SAMPLE_CONTRACTS["mutual_nda"])
        self.assertGreater(msa["overall_score"], nda["overall_score"])


if __name__ == "__main__":
    unittest.main()
