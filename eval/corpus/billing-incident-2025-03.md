# Billing incident report: duplicate charge

## Summary

Invoice LK-2025-004417 was charged twice on 3 March 2025. The customer was refunded the duplicate charge on 5 March 2025.

## Root cause

The payment worker retried a request that had already succeeded, because the payment provider's response timed out. The provider then rejected later retries with error code PAY_DUP_409, which means a payment with the same idempotency key was already completed.

## Fix

Retries now reuse the original idempotency key, so a retried request can never create a second charge.
