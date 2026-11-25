# Training in Mojo and MAX: feasibility notes

Checked 2026-09-28 against public documentation and source. This is architectural research, not a tested implementation or performance claim.

## Verified building blocks

- MAX exposes graph construction through Python. Graphs capture operations for compilation; the API index still describes the surface as inference graphs. This establishes an execution substrate, not automatic differentiation. [Graph](https://max.modular.com/api/python/generated/max.graph.Graph/), [graph API](https://max.modular.com/api/python/graph/).
- Graph `BufferValue` is mutable memory, with `buffer_load` and `buffer_store`; the documentation explicitly describes state persisting across executions. These primitives can represent evolving parameter and optimizer state, although that training use is our inference. [BufferValue](https://max.modular.com/api/python/generated/max.graph.BufferValue/).
- Mojo custom operations integrate into MAX graphs through registration; MAX handles their integration with compilation, memory management, and placement. This offers a route for forward kernels, backward kernels, and optimizer kernels that we implement ourselves. Registration alone does not establish a derivative rule. [Custom ops](https://max.modular.com/develop/custom-ops/).
- MAX now also has a Python `max.experimental` eager tensor, functional-operations, and module API built on its graph/driver layers. It is explicitly unstable. A native Mojo frontend should not be conflated with this Python frontend. [Experimental API](https://max.modular.com/api/python/experimental/).
- The inspected current `max.experimental.tensor.Tensor` source has no `requires_grad` or `backward` method and does provide DLPack interchange. This is a scoped source observation, not proof that no other MAX component can support training or a claim about future plans. [Tensor source](https://github.com/modular/modular/blob/main/max/python/max/experimental/tensor.py).

## Existing related prototype

The independent [max_training repository](https://github.com/YichengDWu/max_training) describes handwritten reverse-mode rules layered on MAX eager operations. It also describes tracing forward, backward, and SGD parameter updates into a single MAX graph, using persistent parameter buffers. Its README explicitly identifies private/experimental APIs and import-time mutation of MAX Python objects. This supports the architectural plausibility of a training layer on MAX but is not first-party support; we have not executed or validated its tests or performance.

## Architectural proposals

For a **Mojo-native library**, own a small tensor abstraction, parameter handles, reverse-mode tape, saved activations, gradient accumulation, and update rules in Mojo. The difficult boundary is tensor execution and differentiation semantics; SGD/Adam equations are a relatively small part. Native device execution can later be complemented by a MAX backend, but directly reusing MAX's Python graph builder would require a bridge and would not by itself yield a pure Mojo implementation.

For the fastest **MAX execution proof**, construct both the forward graph and explicit backward expressions through Python MAX graph APIs, with parameters and optimizer state as runtime inputs or mutable buffers. Ordinary operations can express many derivatives: for `Y = X W`, use `dX = dY Wᵀ` and `dW = Xᵀ dY`, plus reduction for a broadcast bias. Add registered Mojo kernels only where coverage or measured performance needs them. This proposal uses MAX as a compiler/executor; the new library supplies autograd.

Keep these paths distinct. A native Mojo frontend can define a small intermediate operation graph and derivative registry first, then lower it to selected backends. A literal port of an upstream tensor/compiler stack risks duplicating MAX rather than integrating with it.

## First validation gate

Prove an FP32 linear layer plus nonlinear activation and scalar loss on one device, with explicit backward and SGD. Check gradients against finite differences and an independent reference, verify repeated parameter updates without recompilation, then add tape composition and AdamW. Validate shared parameters, broadcasting, reductions, views/aliasing, and saved-value lifetime before increasing operator breadth. Mixed precision, checkpointing, convolution, and distributed training are subsequent scope rather than assumptions of this feasibility argument.
