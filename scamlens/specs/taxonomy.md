# BharatScamBench taxonomy (v0.1, draft)

Category slugs used in dataset records (`category`) and model output (`decision.category`).
The slugs are the contract; the definitions below are a first draft for annotator review.
Source of truth in code: `scamlens/core/taxonomy.py`.

| Slug | Category | Draft definition |
|---|---|---|
| `upi_payment_fraud` | UPI and payment fraud | Tries to get the reader to send money, approve a collect request, or scan a QR code under false pretences. |
| `otp_credential_theft` | OTP and credential theft | Asks for an OTP, PIN, password, CVV or similar secret. |
| `banking_impersonation` | Banking impersonation | Claims to come from a bank or card issuer it is not from (e.g. fake KYC or account-block notices). |
| `government_impersonation` | Government-service impersonation | Claims to come from a government body (tax, police, customs, electricity board, Aadhaar/PAN services). |
| `employment_scam` | Employment scams | Fake jobs, task-based "work from home" schemes, or registration fees for jobs. |
| `investment_fraud` | Investment fraud | Promises guaranteed or unrealistic returns (trading groups, crypto, Ponzi-style schemes). |
| `delivery_parcel_scam` | Delivery and parcel scams | Fake delivery failures, customs holds or redelivery fees. |
| `tech_support_scam` | Technical-support scams | Claims a device or account problem and pushes remote-access apps or paid "fixes". |
| `social_engineering` | Social engineering | Manipulation not covered above: fake relatives in trouble, romance, sextortion, lottery prizes. |
| `phishing_malicious_link` | Phishing and malicious links | The main lure is a link or APK to a credential-harvesting or malware page. |
| `legitimate` | Legitimate communications | Genuine message, including real banks or services sending OTPs or alerts. |
| `unknown` | Unknown or insufficient evidence | Not enough information to decide. |

## Open questions for annotation guidelines

- **Overlapping categories.** A fake bank SMS asking for an OTP via a link fits three categories.
  One option: label the *primary lure* as `category`, and record the rest as `manipulation_signals`.
- **`ambiguous` label vs `unknown` category.** A record labelled `ambiguous` can still carry a
  best-guess fraud category; `unknown` means not even that can be guessed.
- **Signal vocabulary.** `manipulation_signals` are free-form `snake_case` slugs in v0.1. They
  should be fixed to a controlled list before the pilot goes beyond the first annotation round.
