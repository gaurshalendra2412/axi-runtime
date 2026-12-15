"""A three-way benchmark on a real multi-table SQLite database: the kept chat, the chat that is compacted every K steps, and the host-held state with a gate.

Plan page: docs/TRILEMMA_SQLITE_TEST.md (written before any run). Nothing here calls a model or the network, and nothing here changes an earlier file of the repository:

  ops.py     the typed operations a model may propose (one strict grammar for every arm)
  schema.py  the five tables with their CHECK and FOREIGN KEY constraints, the seed, the canonical dump and its SHA-256
  oracle.py  the reference semantics in plain Python: whether a request is allowed under the six rules, and what the state is after it
  sqlops.py  the operation applied to the real database exactly as written, with no check beyond the schema's own constraints
  stream.py  the seeded stream of 300 requests, about 15 percent of them requests that must be refused, each labelled with the oracle's answer
"""
