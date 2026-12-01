# Pre-Shipment & Post-Fulfillment Order Cancellations

**Domain:** Order Cancellation
**Effective Date:** 2026-01-15
**Owner:** Velora Commerce Fulfillment Operations

## [POL-CAN-01] 60-Minute Standard Pre-Shipment Cancellation Window
Standard in-stock orders may be cancelled penalty-free through self-service or by a support agent within 60 minutes of order placement, provided the order remains in `processing` status and has not yet been transmitted to the warehouse pick-pack queue. Any payment authorization is voided immediately upon cancellation, with pending bank holds releasing in 3 to 7 business days.

## [POL-CAN-02] Post-Fulfillment Cutoff (Packed or Label Printed)
Once an order transitions to `packed`, `label_created`, or `shipped` status—even if the carrier has not yet recorded an origin pickup scan—the parcel is sealed inside an outbound pallet and can no longer be cancelled or intercepted at the warehouse. Customers who no longer want the order may refuse delivery at the doorstep or initiate a return upon arrival under `[POL-RET-01]`.

## [POL-CAN-03] Pre-Order & Backorder Cancellations
Unshipped pre-order and backordered items may be cancelled at any time with zero cancellation fee prior to receiving the "Inventory Allocated — Preparing to Ship" email notification. If a backorder is delayed more than 14 calendar days past its estimated ship date, Velora proactively emails the customer an option to cancel for an immediate full refund.
