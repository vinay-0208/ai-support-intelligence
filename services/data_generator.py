"""Deterministic synthetic e-commerce support ticket generator (1,500 labeled tickets)."""

from __future__ import annotations

import csv
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

from app.config import TICKET_CATEGORIES

PRODUCTS = [
    "wireless headphones",
    "winter jacket",
    "ceramic dinnerware set",
    "countertop blender",
    "smartwatch",
    "espresso machine",
    "ergonomic desk chair",
    "leather briefcase",
    "wool coat",
    "running sneakers",
    "camera lens",
    "ultrawide monitor",
    "standing desk frame",
    "hydrating face serum",
    "electric kettle",
    "artisan cheese box",
    "gourmet olive oil",
    "yoga mat bundle",
    "cast-iron skillet",
    "gaming headset",
    "vitamin pack",
    "silk dress",
    "bluetooth speaker",
    "portable charger",
    "cookware set",
    "running shorts",
    "mechanical keyboard",
    "air purifier",
    "coffee grinder",
    "desk lamp",
]

CARRIERS = ["UPS", "FedEx", "USPS", "DHL", "OnTrac"]
BANKS = ["Visa", "Mastercard", "Amex", "Chase debit", "PayPal", "Klarna", "Affirm"]

# Compositional phrase pools per category: (subject_variants, core_scenarios, followups)
# Combining subject + scenario + followup + realistic cross-category distractor phrasing
# avoids verbatim template repetition and produces realistic ML error boundaries.
CATEGORY_POOLS: Dict[str, Dict[str, List[str]]] = {
    "Refund Request": {
        "subjects": [
            "Return request for {product}",
            "Need a refund on my {product}",
            "Returning {product} - not what I expected",
            "Question about {product} return window",
            "Where is my refund for {product}?",
            "Holiday gift return for {product}",
            "Store credit vs card refund on {product}",
            "Partial bundle return for {product}",
            "Clearance {product} return inquiry",
            "Restocking fee on opened {product}",
        ],
        "scenarios": [
            "I received my {product} {days} days ago and it does not fit right. It is unworn with tags still attached.",
            "My {product} arrived {late_days} days ago and the box is still factory sealed. I know it passed 30 days.",
            "I opened the {product} 9 days ago and tried it once, and although it works fine I changed my mind.",
            "Tracking shows my returned {product} reached your warehouse {days} business days ago, yet no credit has posted to my {bank}.",
            "Someone gave me this {product} as a November holiday gift with a gift receipt and I want store credit in January.",
            "I bought this {product} during the 60% off clearance final sale as a Velora Plus member and want to send it back.",
            "I returned one {product} from my Buy 2 Get 1 promotional bundle and my payout was lower than the full sticker price.",
            "The {bank} card I originally used to buy the {product} is now closed, and my return was already approved.",
            "I broke the hygiene seal on the {product} skincare bottle and disliked the scent after testing a drop.",
            "I accidentally clicked reveal on the digital license code for my software purchase and have not installed it.",
            "I ordered the wrong color {product} last week and want to exchange or send it back without losing shipping.",
            "I found the same {product} cheaper elsewhere after delivery and want to know if I can send mine back for money back.",
        ],
        "followups": [
            "Can you email me a return shipping label and confirm when the refund hits my {bank}?",
            "Will I be charged a $7.95 return deduction or a 15% restocking fee?",
            "Please confirm if store credit is available or if my original card gets refunded.",
            "Can you make an exception since I shop here often?",
            "How many business days after warehouse inspection does reimbursement take?",
        ],
    },
    "Delivery Delay": {
        "subjects": [
            "Late {carrier} delivery for {product}",
            "Where is my {product} shipment?",
            "{carrier} tracking stuck for {days} days",
            "Marked delivered by {carrier} but nothing arrived",
            "Weather delay on expedited {product}",
            "Wrong apartment number on shipped {product}",
            "Missing second box from {product} delivery",
            "Customs hold on international {product}",
            "Missed signature delivery for {product}",
            "Overnight {product} arrived late",
        ],
        "scenarios": [
            "I paid for Expedited Two-Day shipping on my {product} and {carrier} still has not delivered it past the promised date.",
            "Tracking for my {product} via {carrier} has shown zero scans for {days} business days at the transit hub.",
            "{carrier} marked my {product} as delivered on my porch 6 hours ago, but I checked everywhere and no parcel is here.",
            "I ordered Priority Overnight before 2 PM EST and {carrier} logged a severe blizzard weather exception delaying arrival.",
            "I typed my old apartment unit by mistake and {carrier} is already out for transit with my {product}.",
            "Only half of my multi-item order arrived in today's {carrier} box and the {product} is not inside.",
            "{carrier} is demanding import VAT and brokerage fees at customs for my {product}, so I refused the parcel.",
            "I missed three adult signature attempts for my $600 {product} and {carrier} is returning it to sender.",
            "My {product} was delivered to my Miami freight forwarder dock by {carrier}, then disappeared overseas.",
            "I placed an overnight order for a {product} at 4:15 PM EST and it took two days to arrive instead of next morning.",
            "My standard ground shipment of {product} has been sitting in transit for 12 business days with {carrier}.",
            "Can {carrier} leave my package at a local pickup locker instead of sending it back to your warehouse?",
        ],
        "followups": [
            "Please open a carrier trace or refund my expedited shipping fee.",
            "Can you intercept the address or reship a replacement right away?",
            "Is there a second tracking number from another warehouse?",
            "How long do I have to wait before you declare this parcel lost?",
            "Will I have to pay a reshipment fee if it bounces back to your warehouse?",
        ],
    },
    "Payment Failure": {
        "subjects": [
            "{bank} declined at checkout for {product}",
            "Charged twice on {bank} for {product}",
            "Pending authorization holds after failed checkout",
            "Gift card balance missing after card decline",
            "Forgot promo code on {product} checkout",
            "Foreign exchange surcharge on {bank} invoice",
            "Chargeback filed with {bank} for {product}",
            "Unauthorized payment on my account!",
            "{bank} BNPL installment still billed",
            "3DS payment verification keeps failing",
        ],
        "scenarios": [
            "My {bank} card failed at checkout due to an AVS billing zip mismatch and my {product} order is stuck in payment_pending.",
            "Your checkout rejected my CVV twice without creating an order, yet {bank} shows two pending authorization holds.",
            "My {bank} statement shows two fully posted and settled charges for the same {product} order from three days ago.",
            "I combined a $100 Velora gift card with my {bank} card, the card declined, and now my gift card balance is zero.",
            "I completed checkout 14 hours ago for my {product} and forgot to apply the active 20% promotional code.",
            "My overseas {bank} billed a 3% foreign transaction currency fee on top of your checkout invoice.",
            "I already opened a formal chargeback dispute with {bank} yesterday for my {product} and want this resolved fast.",
            "Someone hacked my login and ran an unauthorized $410 charge on my saved {bank} card for a {product}.",
            "Even after your refund email, {bank} still drafted my second buy-now-pay-later installment payment today.",
            "Every time I try paying for the {product} with {bank}, the 3D Secure authentication pop-up fails and aborts.",
            "My debit card payment errored out with insufficient funds notice even though my balance covers the {product}.",
            "Why does my credit card show a different billed amount than the subtotal in my receipt?",
        ],
        "followups": [
            "Please void the duplicate hold or refund the extra settled charge.",
            "How long before payment_pending cancels and releases my items?",
            "Can you restore my gift card funds or manually adjust the promo credit?",
            "Please freeze the fraudulent transaction and escalate to billing.",
            "Just send me a direct refund so we can settle the bank dispute.",
        ],
    },
    "Damaged Product": {
        "subjects": [
            "{product} arrived shattered in crushed box",
            "Defective {product} dead out of the box",
            "Cracked {product} found inside intact carton",
            "Wrong item and missing parts in {product} order",
            "Leaking {product} soaked shipping parcel",
            "Perishable {product} arrived warm and spoiled",
            "Dented gift box corner on {product}",
            "High-value {product} arrived bent in transit",
            "Safety defect: {product} sparked and overheated",
            "Transit damage reported 10 days after delivery",
        ],
        "scenarios": [
            "{carrier} delivered my {product} 4 hours ago in a smashed carton and the item inside is completely shattered.",
            "The exterior box looked fine 5 days ago, but when I unboxed the {product} tonight I found a major internal crack.",
            "I unboxed my brand-new {product} yesterday and it is totally dead on arrival—will not power on or charge.",
            "Your warehouse shipped the wrong color {product} and forgot to include the power cable inside the box.",
            "My $780 fragile {product} arrived with a bent frame and cracked glass reservoir right out of the {carrier} parcel.",
            "The glass bottle of {product} broke in transit, leaking oil and leaving sharp glass shards all through the cardboard.",
            "Our refrigerated {product} arrived 2 hours ago with totally melted ice packs and smells warm and spoiled.",
            "The {product} inside is sealed and intact, but the outer retail gift box has a noticeable corner crush.",
            "The defective {product} shorted out, sparked, and burned my wrist! I am contacting my lawyer about this injury.",
            "I waited 10 days after delivery to unpack my {product} and discovered one of the metal legs is badly bent.",
            "Parts of my {product} arrived scratched and chipped even though it was sold as brand new.",
            "The {product} screen has dead pixels straight out of the sealed manufacturer packaging.",
        ],
        "followups": [
            "I have photos of the crushed box, shipping label, foam, and broken item—please send a replacement or refund.",
            "Do I have to mail shattered glass or spoiled food back to get my money back?",
            "Will the 15% opened-electronics restocking fee be waived since it is DOA?",
            "Should I hold onto the shipping packaging for a carrier damage inspection?",
            "Can I get a courtesy credit instead of returning a cosmetically dented gift box?",
        ],
    },
    "Order Cancellation": {
        "subjects": [
            "Cancel my {product} order right away",
            "Stop shipment - cancel {product}",
            "Cancel backordered {product}",
            "Cancel custom engraved {product}",
            "Stop auto-ship {product} subscription",
            "Remove one item from {product} order",
            "Accidental duplicate {product} order - cancel",
            "Cancel pre-order {product} before release",
            "Pause recurring {product} renewal",
            "Label created on {product} - still want to cancel",
        ],
        "scenarios": [
            "I placed an order for a {product} 20 minutes ago and realized I picked the wrong size while it is still processing.",
            "My {product} order from 4 hours ago says Label Created awaiting {carrier} pickup, so please stop it and cancel now.",
            "My backordered {product} has been delayed 3 weeks with no inventory allocation email yet and I want out.",
            "I ordered a custom monogrammed {product} 75 minutes ago and spotted a typo in the engraving initials.",
            "I placed a personalized engraved {product} order three days ago, but our event was called off and I want to cancel.",
            "My auto-replenishment {product} subscription renews in 16 hours—please stop it so tomorrow's order does not ship.",
            "I want to cancel just the {product} from my multi-item order placed 15 minutes ago while keeping the rest.",
            "I pre-ordered the upcoming {product} releasing next month and want to cancel prior to allocation.",
            "My recurring {product} delivery does not renew for 6 more days; please skip this upcoming cycle.",
            "I accidentally clicked checkout twice 10 minutes ago and created duplicate processing orders for the same {product}.",
            "Please void my unshipped order before warehouse pick-pack grabs it off the shelf.",
            "I changed my mind immediately after buying the {product} and need the order stopped before dispatch.",
        ],
        "followups": [
            "Please confirm cancellation before the warehouse packs it.",
            "If removing one item drops my order under $75, will free shipping be recalculated?",
            "Can I refuse delivery if it already has a shipping label printed?",
            "Will I face any cancellation fee on a pre-order or backorder?",
            "Make sure my card is not billed for the upcoming subscription cycle.",
        ],
    },
    "Account / Other": {
        "subjects": [
            "Locked out of account and lost 2FA phone",
            "GDPR / CCPA data export and deletion request",
            "Link guest checkout order to my profile",
            "Merge two Velora accounts under different emails",
            "Why are my Velora Rewards points negative?",
            "Filing FTC complaint and contacting attorney",
            "Velora Plus VIP membership perks question",
            "Password reset link not arriving",
            "Pending loyalty points after {product} delivery",
            "Privacy settings and invoice history question",
        ],
        "scenarios": [
            "I typed my password wrong 5 times and locked my account, and I also lost my authenticator phone for 2FA.",
            "Under GDPR and CCPA, please export all my stored personal data and permanently delete my Velora account.",
            "I checked out as a guest using the exact same Gmail address as my registered profile when ordering a {product}.",
            "I placed orders using both my work email and my personal email and want to merge both accounts into one history.",
            "My Velora Rewards dashboard suddenly shows a negative points balance after I returned an earlier {product}.",
            "I am reporting Velora to the FTC and BBB today and speaking with my attorney about small-claims court.",
            "Before subscribing to Velora Plus VIP, does membership waive standard return fees and override final sale rules?",
            "My password reset email never arrives and I lost access to my old university email address on file.",
            "My {product} was delivered 4 days ago and the loyalty points I earned are still stuck as pending.",
            "How do I update my saved communication preferences, download past tax invoices, and reset 2FA backup codes?",
            "When do unused Velora Rewards points expire if I haven't made a purchase for a year?",
            "Can I delete my profile immediately even while an open return inspection is still pending?",
        ],
        "followups": [
            "What identity verification details do you need to unlock my login?",
            "How many calendar days does a privacy export or deletion take?",
            "Please confirm whether VIP status applies to electronics deadlines too.",
            "Can you verify how rewards point accrual and expiration work?",
            "I expect a supervisor or legal representative to respond promptly.",
        ],
    },
}

# Realistic cross-category noise/ambiguous sentences added probabilistically (~12% of rows)
# so TF-IDF must weigh full context instead of memorizing single keywords.
AMBIGUOUS_DISTRACTORS = [
    "If this cannot be fixed I might just ask for a refund or cancel everything.",
    "I already checked my tracking page and my bank statement twice today.",
    "Honestly I just want my money back or a working item without hassle.",
    "Also I am a Velora Plus member if that changes anything on my order.",
    "My account portal is confusing and does not clearly show what happens next.",
]

OPENERS = [
    "Hello support,",
    "Hi Velora team,",
    "Good afternoon,",
    "Hey there,",
    "Dear customer care,",
    "",
]

SENTIMENT_BY_CATEGORY = {
    "Refund Request": ["Neutral", "Negative", "Positive"],
    "Delivery Delay": ["Negative", "Neutral"],
    "Payment Failure": ["Negative", "Neutral"],
    "Damaged Product": ["Negative", "Neutral"],
    "Order Cancellation": ["Neutral", "Negative", "Positive"],
    "Account / Other": ["Neutral", "Negative", "Positive"],
}


def _infer_urgency(category: str, text: str) -> int:
    lower = text.lower()
    if any(k in lower for k in ("lawyer", "attorney", "ftc", "chargeback", "unauthorized", "hacked", "burned", "spoiled")):
        return 5
    if any(k in lower for k in ("leaking", "shattered", "melted", "urgent", "porch", "twice", "duplicate")):
        return 4
    if category in ("Payment Failure", "Delivery Delay", "Damaged Product"):
        return 3
    if category == "Account / Other" and any(k in lower for k in ("gdpr", "ccpa", "locked", "2fa")):
        return 3
    return 2


def generate_synthetic_dataset(
    output_path: Path,
    n_per_class: int = 250,
    seed: int = 42,
) -> List[Dict[str, object]]:
    """Generate a deterministic, class-balanced synthetic e-commerce ticket CSV."""
    rng = random.Random(seed)
    base_time = datetime(2026, 11, 15, 9, 0, tzinfo=timezone.utc)
    records: List[Dict[str, object]] = []
    ticket_num = 1

    for category in TICKET_CATEGORIES:
        pool = CATEGORY_POOLS[category]
        for _ in range(n_per_class):
            product = rng.choice(PRODUCTS)
            carrier = rng.choice(CARRIERS)
            bank = rng.choice(BANKS)
            days = rng.randint(5, 18)
            late_days = rng.randint(32, 44)
            order_id = f"ORD-2026-{10000 + ticket_num}"

            fmt_kwargs = {
                "product": product,
                "carrier": carrier,
                "bank": bank,
                "days": days,
                "late_days": late_days,
                "order_id": order_id,
            }

            subject = rng.choice(pool["subjects"]).format(**fmt_kwargs)
            scenario = rng.choice(pool["scenarios"]).format(**fmt_kwargs)
            followup = rng.choice(pool["followups"]).format(**fmt_kwargs)
            opener = rng.choice(OPENERS)

            body_parts = [p for p in (opener, scenario, followup) if p]
            if rng.random() < 0.14:
                body_parts.append(rng.choice(AMBIGUOUS_DISTRACTORS))
            if rng.random() < 0.45:
                body_parts.append(f"Order reference: {order_id}.")
            body = " ".join(body_parts)

            sentiment = rng.choice(SENTIMENT_BY_CATEGORY[category])
            urgency = _infer_urgency(category, f"{subject} {body}")
            created_at = base_time + timedelta(
                days=rng.randint(0, 15),
                hours=rng.randint(0, 23),
                minutes=rng.randint(0, 59),
            )

            records.append(
                {
                    "external_id": f"SYN-{ticket_num:04d}",
                    "order_id": order_id,
                    "subject": subject,
                    "body": body,
                    "category": category,
                    "sentiment": sentiment,
                    "urgency_score": urgency,
                    "created_at": created_at.isoformat(),
                }
            )
            ticket_num += 1

    rng.shuffle(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "external_id",
        "order_id",
        "subject",
        "body",
        "category",
        "sentiment",
        "urgency_score",
        "created_at",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    return records


if __name__ == "__main__":
    out = Path("data/tickets_synthetic.csv")
    rows = generate_synthetic_dataset(out, n_per_class=250, seed=42)
    print(f"Generated {len(rows)} synthetic tickets at {out}")
