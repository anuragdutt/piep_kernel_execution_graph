# Module graphs

One file per model, parallelism, GPU count and phase: every module call of one pass in execution order, and
the calls it needs. Traced from the engine with `torch.fx` by `experiments/make_catalog.py`; do not edit by hand.

The drawings show one block per GPU; the real models repeat the block 32 to 80 times. Orange is communication,
grey the residual additions, which are listed but get no predictor. Prefill and decode have the same graph and
differ in tensor sizes.

### TP: every GPU does this at the same time
```mermaid
flowchart LR
  n0["embedding"]
  n1["norm"]
  n0 --> n1
  n2["attention"]
  n1 --> n2
  n3["allreduce"]
  n2 --> n3
  style n3 fill:#f6c177,color:#000
  n4["add"]
  n0 --> n4
  n3 --> n4
  style n4 fill:#e0e0e0,color:#000
  n5["norm"]
  n4 --> n5
  n6["mlp"]
  n5 --> n6
  n7["allreduce"]
  n6 --> n7
  style n7 fill:#f6c177,color:#000
  n8["add"]
  n4 --> n8
  n7 --> n8
  style n8 fill:#e0e0e0,color:#000
  n9["norm"]
  n8 --> n9
  n10["head"]
  n9 --> n10
```

### PP on 2 GPUs: one after the other
```mermaid
flowchart LR
  n0["embedding<br/>GPU 0"]
  n1["norm<br/>GPU 0"]
  n0 --> n1
  n2["attention<br/>GPU 0"]
  n1 --> n2
  n3["add<br/>GPU 0"]
  n0 --> n3
  n2 --> n3
  style n3 fill:#e0e0e0,color:#000
  n4["norm<br/>GPU 0"]
  n3 --> n4
  n5["mlp<br/>GPU 0"]
  n4 --> n5
  n6["add<br/>GPU 0"]
  n3 --> n6
  n5 --> n6
  style n6 fill:#e0e0e0,color:#000
  n7["transfer<br/>GPU 0>1"]
  n6 --> n7
  style n7 fill:#f6c177,color:#000
  n8["norm<br/>GPU 1"]
  n7 --> n8
  n9["attention<br/>GPU 1"]
  n8 --> n9
  n10["add<br/>GPU 1"]
  n7 --> n10
  n9 --> n10
  style n10 fill:#e0e0e0,color:#000
  n11["norm<br/>GPU 1"]
  n10 --> n11
  n12["mlp<br/>GPU 1"]
  n11 --> n12
  n13["add<br/>GPU 1"]
  n10 --> n13
  n12 --> n13
  style n13 fill:#e0e0e0,color:#000
  n14["norm<br/>GPU 1"]
  n13 --> n14
  n15["head<br/>GPU 1"]
  n14 --> n15
  n16["token_return<br/>GPU 1>0"]
  n15 --> n16
  style n16 fill:#f6c177,color:#000
```

### DP: every GPU does this for its share of the batch
```mermaid
flowchart LR
  n0["embedding"]
  n1["norm"]
  n0 --> n1
  n2["attention"]
  n1 --> n2
  n3["add"]
  n0 --> n3
  n2 --> n3
  style n3 fill:#e0e0e0,color:#000
  n4["norm"]
  n3 --> n4
  n5["mlp"]
  n4 --> n5
  n6["add"]
  n3 --> n6
  n5 --> n6
  style n6 fill:#e0e0e0,color:#000
  n7["norm"]
  n6 --> n7
  n8["head"]
  n7 --> n8
```

### DP: once, after the last token
```mermaid
flowchart LR
  n0["allgather"]
  style n0 fill:#f6c177,color:#000
```
