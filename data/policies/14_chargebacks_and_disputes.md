# Chargebacks, Unauthorized Transactions & BNPL Billing

**Domain:** Payment Failure
**Effective Date:** 2026-02-01
**Owner:** Velora Commerce Risk & Billing Compliance

## [POL-PAY-07] Active Chargebacks & Bank Dispute Freeze
Once a customer initiates a formal credit card chargeback or PayPal dispute with their financial institution, Velora's billing system locks the order against direct merchant refunds to prevent double recovery. Frontline agents must not issue a manual refund or store credit on an order with an active dispute; instead, escalate the ticket immediately to Billing Compliance at Urgency 5 and advise the customer that resolution proceeds through their card issuer unless they formally withdraw the dispute in writing.

## [POL-PAY-08] Unauthorized or Fraudulent Transaction Claims
If a customer reports an unrecognized Velora charge or suspects unauthorized account use, agents must immediately trigger an account security hold, attempt a pre-shipment warehouse intercept if the order has not yet been handed to the carrier, and escalate to the Fraud Operations team at Urgency 5. Customers should simultaneously notify their card issuer to secure their payment instrument.

## [POL-PAY-09] Buy-Now-Pay-Later (Klarna & Affirm) Refunds
For orders financed through Klarna, Affirm, or Afterpay, Velora transmits full or partial refund instructions directly to the BNPL provider upon approval. Any adjustments to remaining installment schedules, interest accrual, or refund credit to linked bank accounts are managed exclusively by the BNPL provider and typically reflect within 5 to 10 business days.
