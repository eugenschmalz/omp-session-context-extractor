# Architecture

```mermaid
flowchart LR
    A[CLI and source resolution] --> B[Bounded JSONL snapshot]
    B --> C[Typed parsing]
    C --> D[Branch graph]
    D --> E[Privacy projection]
    E --> F[Selection and budgets]
    F --> G[Markdown output]
```

The storage layer validates header identity, rejects duplicate keys, bounds line sizes, and detects truncation. An optional OMP title may precede the session header. The snapshot is read-only and bounded at its initial size. Branch graph validation rejects malformed ancestry. Projection includes user and assistant visible text and compaction summaries, not tool or thinking content. Rendering reports warnings and enforces a character budget. Session content remains untrusted even after projection.
