# Custom Orders, Subscriptions & Partial Order Cancellations

**Domain:** Order Cancellation
**Effective Date:** 2026-02-01
**Owner:** Velora Commerce Fulfillment & Subscriptions

## [POL-CAN-04] Personalized, Engraved & Made-to-Order Cancellations
Custom-engraved, monogrammed, or made-to-order merchandise may only be cancelled within 2 hours of checkout before workshop fabrication begins. Once production has started, custom orders are strictly non-cancellable and non-returnable unless the finished item contains a manufacturing defect or spelling error introduced by Velora.

## [POL-CAN-05] Auto-Replenishment & Subscription Cancellation Cutoff
Recurring auto-replenishment subscriptions must be paused, skipped, or cancelled at least 48 hours before the scheduled renewal billing timestamp displayed in the customer's Subscriptions dashboard. Cancellation requests submitted within 48 hours of renewal stop all *future* cycles, but the current cycle's order processes and ships normally and is governed by standard return rules under `[POL-RET-01]`.

## [POL-CAN-06] Partial Item Cancellation & Free-Shipping Recalculation
Customers may cancel individual line items from a multi-item order while the order remains in `processing` status within the 60-minute window (`[POL-CAN-01]`). If cancelling an item reduces the remaining order subtotal below the $75 free-shipping threshold, the standard $7.95 ground shipping charge is automatically applied to the remaining items unless the customer holds active Velora Plus membership.
