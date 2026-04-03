# DDP Tuning Notes

The primary tuning knob in this repo is `bucket_cap_mb`.

## Why this knob matters
Smaller buckets can start all-reduce earlier in backward, which may increase communication/computation overlap. If buckets become too small, communication overhead can rise and offset the benefit.

## Secondary knobs in scope
- `gradient_as_bucket_view`
- `static_graph`
- AMP dtype
- effective batch size

## What not to do
Do not change the model, the sequence length, and the dtype all at once and then claim the gain came from DDP tuning.
