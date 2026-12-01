# Duplicate Charges, Promo Adjustments & Currency Fees

**Domain:** Payment Failure
**Effective Date:** 2026-01-20
**Owner:** Velora Commerce Finance & Billing

## [POL-PAY-04] Verified Duplicate Settled Charges
If a customer's bank statement shows two or more *posted/settled* (non-pending) charges for a single order ID, Velora immediately verifies gateway settlement records and refunds the duplicate captured amount in full. Refunds for verified duplicate captures process within 3 to 5 business days back to the original card. Pending duplicate lines that have not settled follow `[POL-PAY-02]` and drop off automatically without refund action.

## [POL-PAY-05] Retroactive Promo Code & Price Adjustments
If a customer forgets to enter a valid, active promotional code during checkout, agents may grant a one-time retroactive price adjustment provided the request is submitted within 48 hours of order placement and the order satisfies all promo eligibility rules (minimum spend, eligible SKUs). Promotional codes cannot be stacked retroactively with clearance/final-sale discounts or applied to orders older than 48 hours.

## [POL-PAY-06] Foreign Exchange Spreads & International Card Fees
Velora bills international customers in the exact checkout currency displayed on the order confirmation. Any foreign transaction surcharges (typically 1%–3%) or currency-conversion spreads assessed by the customer's card-issuing bank are third-party banking fees outside Velora's control and are strictly non-refundable, including when an order is subsequently refunded.
