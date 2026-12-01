# Failed Payments, Checkout Declines & Authorization Holds

**Domain:** Payment Failure
**Effective Date:** 2026-01-15
**Owner:** Velora Commerce Payments & Fraud

## [POL-PAY-01] Checkout Declines (AVS, CVV, 3DS & Insufficient Funds)
Orders that fail payment gateway verification due to billing address (AVS) mismatch, incorrect CVV, insufficient funds, or abandoned 3D Secure (3DS) authentication are placed in `payment_pending` status for 24 hours. Customers receive a secure payment-update link to retry with corrected details or an alternate card; if unpaid after 24 hours, the order automatically cancels without penalty and reserved inventory is released.

## [POL-PAY-02] Pending Authorization Holds After Declined Attempts
When a checkout attempt is declined for AVS or CVV mismatch, the card-issuing bank may still display a temporary "pending" authorization hold on the customer's online statement. Velora does not collect funds on declined transactions, and pending holds drop off automatically within 3 to 7 business days depending on the issuing bank. Velora cannot manually accelerate bank hold release unless the bank accepts a formal merchant void fax/letter upon customer request.

## [POL-PAY-03] Split Gift Card & Credit Card Payment Failures
If a customer applies a Velora gift card alongside a secondary credit or debit card and the secondary card declines, the checkout fails cleanly and the reserved gift card balance is automatically restored to the gift card within 2 hours. If the gift card balance does not reflect restoration after 2 hours, agents can manually verify the gateway void ID and reissue the balance immediately.
