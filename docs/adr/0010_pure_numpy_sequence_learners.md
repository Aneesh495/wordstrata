# ADR-0010: Pure-NumPy/SciPy Original Sequence Learners over Heavy Deep Frameworks

- **Status**: Accepted
- **Context**: Heavy ML runtimes (such as multi-gigabyte wheel stacks) consume scarce local budget under the 5.0 GB cap and obscure gradient/parameter accounting behind opaque autograd wrappers.
- **Decision**: Author `TemporalSequenceNet` and `CausalGatedSequenceEncoder` directly in NumPy/SciPy (`models_sequence.py`, `sequence_transformer.py`) with explicit forward passes, analytical BPTT/backprop gradients, AdamW, cosine decay, and atomic `.npz` state checkpoints.
- **Consequences**: Python dependencies remain ~40 MB total, every gradient norm and parameter update is directly auditable, and 3-seed + 22-config ablation campaigns finish rapidly on CPU.
