# Triton Notes for Interview Prep

## Core execution model
Triton programs are launched over a logical grid. Each program instance is identified by a `program_id`, and each program usually handles a block or tile of the workload.

## Why that matters
This lets you reason in tiles rather than single threads. The key performance levers become:

- tile size
- memory access pattern
- masking strategy
- warp count
- pipeline stage count

## Important concepts used in this repo
### Masks
Masks let the kernel safely handle edge tiles where the sequence length is not a multiple of the tile size.

### Coalesced access
If adjacent threads read adjacent memory addresses, bandwidth usage is usually better. Bad access patterns can erase theoretical gains from fusion.

### Kernel fusion
The fused-attention path reduces intermediate writes compared with the classic unfused sequence of operations.

### Register pressure vs occupancy
Large tiles can reduce loop overhead but may hurt occupancy or increase register use. That is why the repo includes a config-sweep path instead of assuming one universal winner.

## Why Triton was chosen
It gives a readable Python-first route to GPU kernel experimentation while still exposing low-level knobs that matter in real performance work.
