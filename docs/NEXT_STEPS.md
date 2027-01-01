# TrustDoc — Next Steps

All planned milestones (`M1`–`M13`, Phases `0`–`14`) are complete and verified.

## Potential Future Extensions
1. **Domain-Adapted NLI Verifier**: Fine-tune `nli-deberta-v3-small` on template-linearized key-value tuples to reduce pipe-serialization false abstentions on phone/fax/code fields.
2. **Cross-Benchmark Generalization**: Extend the validated FUNSD pipeline to multi-page `DocVQA`, `MMDocRAG`, and `VRD-UQA` splits.
3. **Interactive UI Wrapper**: Optionally expose `TrustDocPipeline` over FastAPI/web frontend using existing visual overlay outputs.
