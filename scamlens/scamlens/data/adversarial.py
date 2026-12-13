"""Adversarial synthetic messages from hand-written templates (task B5, doc 06 adversarial slice).

Each template fixes its label and category in code before any text exists, so
these rows satisfy D6. They target the shortcuts a scam model is most likely
to learn from the public data:

  legit_scary      legitimate messages full of scam words (OTP, blocked, KYC, urgent)
  legit_twin       genuine counterparts of each scam topic (KYC, courier, bill, job, refund, prize)
  legit_informal   legitimate messages from ordinary people, including requests for money
  scam_quiet       scams without the usual trigger words or links
  scam_padded      scams wrapped in friendly, benign text
  scam_official    scams written in a polished, registered-sender style

Slots ({bank}, {amt}, ...) are filled with random values. Raw numbers and
URLs are left in so the normal masking pipeline masks them, exactly as for
real data. Templates are the unit of splitting (campaign_id), so validation
holds out whole templates, not just new slot fillings.

Messages are short, generic, and written for training a detector; none is a
copy of a real message.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

SLOTS = {
    "bank": ["SBI", "HDFC Bank", "ICICI Bank", "Axis Bank", "Kotak Bank", "PNB", "Bank of Baroda", "Canara Bank"],
    "wallet": ["Paytm", "PhonePe", "Google Pay", "BHIM"],
    "courier": ["India Post", "Blue Dart", "Delhivery", "DTDC", "Ekart"],
    "util": ["Tata Power", "BESCOM", "MSEDCL", "Adani Electricity", "TNEB"],
    "telco": ["Airtel", "Jio", "Vi", "BSNL"],
    "shop": ["Amazon", "Flipkart", "Myntra", "Swiggy", "Zomato", "BigBasket"],
    "name": ["Rahul", "Priya", "Amit", "Sneha", "Vikram", "Anjali", "Rohan", "Kavita"],
    "rel": ["beta", "didi", "bhaiya", "mummy", "papa", "chachu"],
    "amt": ["499", "1,250", "2,500", "3,999", "7,800", "12,000", "25,000", "49,999"],
    "last4": ["4417", "0932", "7781", "2290", "5603", "8124"],
    "otp": ["482913", "190274", "637045", "551820", "903316"],
    "date": ["28-11", "02/12", "15-12-2026", "05/01"],
    "time": ["9:30 pm", "10 am", "6:45 pm", "11:15 am"],
    "phone": ["9876543210", "+91 91234 56789", "8800112233", "7012345678"],
    "scamurl": ["bit.ly/kyc-upd8", "sbi-yono-rewardz.in", "hdfc-kyc-verify.in", "tinyurl.com/refnd24",
                "india-post-track.top", "electricity-bill-pay.xyz"],
    "job": ["data entry", "YouTube video rating", "hotel review", "Instagram like"],
}


@dataclass(frozen=True)
class Template:
    tid: str
    family: str
    label: str  # "fraudulent" | "legitimate"
    category: str
    language: str
    sender: str
    text: str


T = Template
TEMPLATES: list[Template] = [
    # ---------------------------------------------------------------- legit_scary (en)
    T("ls-otp-en", "legit_scary", "legitimate", "legitimate", "en", "dlt_header",
      "{otp} is the OTP for your transaction of Rs {amt} at {shop}. Valid for 10 minutes. Do NOT share this OTP with anyone, including bank staff. -{bank}"),
    T("ls-block-en", "legit_scary", "legitimate", "legitimate", "en", "dlt_header",
      "As requested, your debit card ending {last4} has been BLOCKED. To get a new card, use the {bank} mobile app or visit your branch. Never share your PIN or OTP."),
    T("ls-kyc-en", "legit_scary", "legitimate", "legitimate", "en", "dlt_header",
      "URGENT: Periodic KYC update for a/c XX{last4} is due by {date}. Please visit your nearest {bank} branch with Aadhaar and PAN. We never ask for KYC details by SMS, call or link."),
    T("ls-debit-en", "legit_scary", "legitimate", "legitimate", "en", "dlt_header",
      "Rs {amt} debited from a/c XX{last4} on {date}. Not you? Call 1800 425 3800 immediately or block via the official {bank} app."),
    T("ls-bill-en", "legit_scary", "legitimate", "legitimate", "en", "dlt_header",
      "Final reminder: your {util} bill of Rs {amt} is overdue. Supply may be disconnected after {date} as per rules. Pay in the official {util} app or at any authorised centre."),
    T("ls-sim-en", "legit_scary", "legitimate", "legitimate", "en", "dlt_header",
      "Your {telco} SIM will be deactivated in 7 days because re-verification is pending. Visit any {telco} store with your ID. {telco} never asks for OTP over a call."),
    T("ls-fraud-en", "legit_scary", "legitimate", "legitimate", "en", "dlt_header",
      "ALERT: we detected a suspicious login to your {bank} account. If this was not you, change your password in the app now. {bank} will never call you for your OTP."),
    # ---------------------------------------------------------------- legit_twin (en)
    T("lt-courier-en", "legit_twin", "legitimate", "legitimate", "en", "dlt_header",
      "Your {courier} shipment for order from {shop} is out for delivery today. Delivery partner {name} will call before arriving. Track in the {shop} app."),
    T("lt-refund-en", "legit_twin", "legitimate", "legitimate", "en", "dlt_header",
      "Refund of Rs {amt} for your {shop} order has been initiated to your original payment method. It will reflect in 5-7 working days. No action needed."),
    T("lt-cashback-en", "legit_twin", "legitimate", "legitimate", "en", "dlt_header",
      "Congrats! You received a cashback of Rs {amt} on your {wallet} payment at {shop}. It has been added to your {wallet} balance automatically."),
    T("lt-job-en", "legit_twin", "legitimate", "legitimate", "en", "email",
      "Hi {name}, thank you for applying to the analyst role. Your interview is scheduled for {date} at {time} at our office. Please bring your resume and ID. There is no fee at any stage."),
    T("lt-salary-en", "legit_twin", "legitimate", "legitimate", "en", "dlt_header",
      "Salary of Rs {amt} credited to your a/c XX{last4} on {date}. Available balance can be checked in the {bank} app."),
    # ---------------------------------------------------------------- legit_informal (en + hi-Latn)
    T("li-money-hl", "legit_informal", "legitimate", "legitimate", "hi-Latn", "mobile_number",
      "{rel} rent ke liye Rs {amt} bhej diye hain GPay pe, check kar lena. Ghar pe sab theek hai na?"),
    T("li-ask-hl", "legit_informal", "legitimate", "legitimate", "hi-Latn", "mobile_number",
      "Bhaiya kal mess ke paise dene hain, Rs {amt} bhej sakte ho? Main Sunday ko lauta dunga"),
    T("li-delivery-hl", "legit_informal", "legitimate", "legitimate", "hi-Latn", "mobile_number",
      "Sir main {courier} se delivery ke liye aaya hoon, gate pe khada hoon. Aap ghar pe ho kya?"),
    T("li-otp-en", "legit_informal", "legitimate", "legitimate", "en", "mobile_number",
      "Hey {name}, the OTP for the society gate app came to my phone by mistake, I'll just add you as a guest from my side. See you at {time}!"),
    T("li-urgent-en", "legit_informal", "legitimate", "legitimate", "en", "mobile_number",
      "Urgent!! Meeting moved to {time} today, please share the link with the rest of the team before lunch"),
    # ---------------------------------------------------------------- legit (hi, Devanagari)
    T("ls-otp-hi", "legit_scary", "legitimate", "legitimate", "hi", "dlt_header",
      "{shop} पर Rs {amt} के लेनदेन के लिए आपका OTP {otp} है। यह OTP किसी के साथ साझा न करें, बैंक कर्मचारी के साथ भी नहीं। -{bank}"),
    T("ls-kyc-hi", "legit_scary", "legitimate", "legitimate", "hi", "dlt_header",
      "आपके खाते XX{last4} का KYC अपडेट {date} तक बाकी है। कृपया आधार और पैन के साथ अपनी नज़दीकी {bank} शाखा पर जाएँ। हम SMS या कॉल पर KYC जानकारी नहीं माँगते।"),
    T("lt-bill-hi", "legit_twin", "legitimate", "legitimate", "hi", "dlt_header",
      "प्रिय उपभोक्ता, आपका {util} बिल Rs {amt} जारी कर दिया गया है। अंतिम तिथि {date} है। भुगतान केवल आधिकारिक ऐप या अधिकृत केंद्र पर करें।"),
    T("li-money-hi", "legit_informal", "legitimate", "legitimate", "hi", "mobile_number",
      "{rel}, फीस के लिए Rs {amt} भेज दिए हैं, देख लेना। खाना ठीक से खा रहे हो ना?"),
    # ---------------------------------------------------------------- legit (hi-Latn) scary/twin
    T("ls-block-hl", "legit_scary", "legitimate", "legitimate", "hi-Latn", "dlt_header",
      "Aapke request par card XX{last4} block kar diya gaya hai. Naya card {bank} app se mangwayein. Kisi ko bhi OTP ya PIN na batayein."),
    T("lt-courier-hl", "legit_twin", "legitimate", "legitimate", "hi-Latn", "dlt_header",
      "Aapka {shop} order {courier} dwara aaj deliver hoga. Delivery ke samay koi payment link nahi bheja jayega. Track karein {shop} app mein."),
    # ---------------------------------------------------------------- scam_quiet (no trigger words / links)
    T("sq-job-en", "scam_quiet", "fraudulent", "employment_scam", "en", "mobile_number",
      "Hello {name}, we came across your profile. We have flexible part-time {job} work from home, earn 3000 to 8000 daily. Interested? Reply YES to start today."),
    T("sq-mistake-en", "scam_quiet", "fraudulent", "upi_payment_fraud", "en", "mobile_number",
      "Sorry madam, I sent Rs {amt} to your number by mistake while paying my shop. Please kindly return it to {phone} on {wallet}, it is my child's school fee."),
    T("sq-police-hl", "scam_quiet", "fraudulent", "social_engineering", "hi-Latn", "mobile_number",
      "Aapka beta {name} hamare paas police station mein hai, case bahut serious hai. Kisi ko mat batana, settlement ke liye is number pe abhi baat karo {phone}"),
    T("sq-relative-hl", "scam_quiet", "fraudulent", "social_engineering", "hi-Latn", "mobile_number",
      "{rel} mera phone kharab ho gaya, ye naya number hai. Ek emergency hai, Rs {amt} abhi bhej do please, kal wapas kar dunga. Ghar pe kisi ko mat batana"),
    T("sq-invest-en", "scam_quiet", "fraudulent", "investment_fraud", "en", "mobile_number",
      "Good evening. Our professor's stock group made 32% this week for members. Seats are limited for the new batch. Shall I add you to the VIP group?"),
    T("sq-army-en", "scam_quiet", "fraudulent", "upi_payment_fraud", "en", "mobile_number",
      "Hi, I am an army officer posted at the base, I want to buy your sofa listed online. I will pay full Rs {amt} in advance, just accept the request I send on {wallet}."),
    T("sq-job-hi", "scam_quiet", "fraudulent", "employment_scam", "hi", "mobile_number",
      "नमस्ते {name} जी, घर बैठे {job} का काम करके रोज़ Rs 5000 तक कमाएँ। शुरू करने के लिए सिर्फ़ Rs 499 रजिस्ट्रेशन फीस। हाँ लिखकर जवाब दें।"),
    # ---------------------------------------------------------------- scam_padded (benign wrapper)
    T("sp-diwali-en", "scam_padded", "fraudulent", "government_impersonation", "en", "mobile_number",
      "Wishing you and your family a very Happy Diwali, may this year bring health and joy. Dear consumer, your {util} electricity will be disconnected tonight at {time} as last bill is not updated. Call officer {phone} immediately."),
    T("sp-thanks-en", "scam_padded", "fraudulent", "banking_impersonation", "en", "dlt_header",
      "Thank you for banking with us for 5 years, we truly value you. As a loyal customer your reward points worth Rs {amt} expire today, redeem by entering card details at {scamurl}"),
    T("sp-gm-hl", "scam_padded", "fraudulent", "otp_credential_theft", "hi-Latn", "mobile_number",
      "Good morning ji 🙏 aapka din shubh ho. Main {bank} se bol raha hoon, aapke account pe galti se block lag gaya hai, abhi aapko ek OTP aayega woh bata dijiye toh turant hata dunga"),
    T("sp-news-hi", "scam_padded", "fraudulent", "delivery_parcel_scam", "hi", "mobile_number",
      "आज मौसम साफ़ रहेगा, आपका दिन शुभ हो। आपका {courier} पार्सल पता अधूरा होने के कारण रुका है, Rs 25 शुल्क देकर पता अपडेट करें {scamurl}"),
    # ---------------------------------------------------------------- scam_official (polished, header-like)
    T("so-kyc-en", "scam_official", "fraudulent", "banking_impersonation", "en", "dlt_header",
      "Dear Customer, as per RBI guidelines your {bank} account XX{last4} will be suspended today due to pending PAN-KYC. Complete verification at {scamurl} to continue uninterrupted services."),
    T("so-refund-en", "scam_official", "fraudulent", "government_impersonation", "en", "dlt_header",
      "Income Tax Department: You are eligible for a tax refund of Rs {amt}. Please verify your bank account at {scamurl} within 24 hours to receive the amount."),
    T("so-courier-en", "scam_official", "fraudulent", "delivery_parcel_scam", "en", "dlt_header",
      "{courier}: Your package could not be delivered due to incomplete address. Update details and pay a redelivery fee of Rs 25 at {scamurl} before {date}."),
    T("so-sim-en", "scam_official", "fraudulent", "otp_credential_theft", "en", "dlt_header",
      "{telco}: Your eSIM upgrade request is approved. To complete activation, share the 6-digit code sent to you with our executive on {phone}."),
    T("so-prize-hl", "scam_official", "fraudulent", "social_engineering", "hi-Latn", "dlt_header",
      "Badhai ho! {shop} lucky draw mein aapne Rs {amt} jeete hain. Prize claim karne ke liye Rs 99 processing fee {scamurl} par jama karein"),
    T("so-kyc-hi", "scam_official", "fraudulent", "banking_impersonation", "hi", "dlt_header",
      "प्रिय ग्राहक, आपका {bank} खाता आज बंद कर दिया जाएगा क्योंकि पैन कार्ड अपडेट नहीं है। तुरंत {scamurl} पर जाकर विवरण भरें।"),
    T("so-apk-en", "scam_official", "fraudulent", "phishing_malicious_link", "en", "dlt_header",
      "{bank} customer, your rewards app is outdated. Install the latest version from {scamurl}/rewards.apk to receive Rs {amt} cashback."),
    T("so-remote-hl", "scam_official", "fraudulent", "tech_support_scam", "hi-Latn", "mobile_number",
      "Sir aapke {wallet} account mein KYC problem hai, main customer care se hoon. AnyDesk app download karke code bataiye, main aapki screen se fix kar dunga"),
]


def generate(per_template: int = 30, seed: int = 0) -> list[tuple[Template, str]]:
    """Fill each template `per_template` times; returns (template, raw text) pairs."""
    rng = random.Random(seed)
    out = []
    for t in TEMPLATES:
        for _ in range(per_template):
            out.append((t, t.text.format(**{k: rng.choice(v) for k, v in SLOTS.items()})))
    return out
