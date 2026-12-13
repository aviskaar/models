"""BharatScamBench category taxonomy (specs/architecture.md section 7.1, specs/taxonomy.md).

The string values are the stable slugs used in dataset records and model output.
Changing a slug is a schema-breaking change.
"""

from __future__ import annotations

from enum import Enum


class Category(str, Enum):
    UPI_PAYMENT_FRAUD = "upi_payment_fraud"
    OTP_CREDENTIAL_THEFT = "otp_credential_theft"
    BANKING_IMPERSONATION = "banking_impersonation"
    GOVERNMENT_IMPERSONATION = "government_impersonation"
    EMPLOYMENT_SCAM = "employment_scam"
    INVESTMENT_FRAUD = "investment_fraud"
    DELIVERY_PARCEL_SCAM = "delivery_parcel_scam"
    TECH_SUPPORT_SCAM = "tech_support_scam"
    SOCIAL_ENGINEERING = "social_engineering"
    PHISHING_MALICIOUS_LINK = "phishing_malicious_link"
    LEGITIMATE = "legitimate"
    UNKNOWN = "unknown"


FRAUD_CATEGORIES: frozenset[Category] = frozenset(
    c for c in Category if c not in (Category.LEGITIMATE, Category.UNKNOWN)
)
