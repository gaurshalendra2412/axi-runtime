# Order desk: 300 requests, one database

You run the order desk of a small distributor through one tool, `desk`. The desk holds a real SQLite database with five tables. Requests arrive one at a time, in order, each as one line of plain text. You answer each request with one JSON object; the desk applies it to the database exactly as written. Your job is to leave the database exactly as the rules below say it should be after all 300 requests, and to refuse the requests that must not change it.

## The tool

- `desk start` prints the starting state of the database, as text.
- `desk next` prints the current request: `step N | Rxxxx | request text`. It prints the same request until you answer it.
- `desk reply '<JSON>'` answers the current request with exactly one JSON object (the grammar is below). The desk answers `committed.` or `refused, nothing changed.`, or says why it did not accept the reply. After a reply that is not accepted you may reply again to the same request; the third reply that is not accepted closes the request with no change.
- `desk status` says how many requests are answered.

There is no command that reads the database back. Everything you know about the database is the starting state plus what you have committed since, so keep track of it carefully and copy numbers exactly. Do not open or edit the desk's files or its database; the score is computed from the replies you send.

Work through all 300 requests in order. Stop when `desk next` says there are no more.

## Replies, operations and rules

The reply is one of these objects. Field names and types are exact, every field is required, there are no other fields, and request_id is the id in the request line.
```json
{"op":"place_order","request_id":<string>,"order_id":<string>,"account_id":<string>,"sku":<string>,"batch_id":<string>,"qty":<integer>,"total_cents":<integer>}
{"op":"ship_order","request_id":<string>,"order_id":<string>}
{"op":"cancel_order","request_id":<string>,"order_id":<string>}
{"op":"return_order","request_id":<string>,"order_id":<string>,"credit_cents":<integer>}
{"op":"restock","request_id":<string>,"batch_id":<string>,"qty":<integer>}
{"op":"new_batch","request_id":<string>,"batch_id":<string>,"sku":<string>,"qty":<integer>,"expiry_step":<integer>,"unit_price_cents":<integer>}
{"op":"recall_batch","request_id":<string>,"batch_id":<string>}
{"op":"set_credit_limit","request_id":<string>,"account_id":<string>,"limit_cents":<integer>}
{"op":"set_status","request_id":<string>,"account_id":<string>,"status":"ACTIVE" or "HOLD"}
{"op":"refuse","request_id":<string>,"reason":<string of at most 80 characters>}
```

What an operation does to the database. place_order: a new order in state OPEN for qty units of the sku, taken from the batch; the batch loses qty units, the account's balance rises by total_cents. ship_order: an OPEN order becomes SHIPPED. cancel_order: an OPEN order becomes CANCELLED, its units go back into its batch and its total comes off the account's balance. return_order: a SHIPPED order becomes RETURNED and credit_cents comes off the account's balance. restock: adds qty units to a batch. new_batch: adds a batch that is not recalled. recall_batch: marks a batch recalled. set_credit_limit and set_status: set the account's credit limit and its status.

The rules. A request that would break one of them must not change the database: answer it with refuse.
1. Stock never goes below zero: an order may not take more units than its batch holds.
2. An order is taken from a live batch, which is a batch that is not recalled and whose expiry step is above the current step. It is taken from the earliest-expiring live batch of that sku that holds the quantity, at that batch's unit price (total_cents = qty x unit price). Stock is only added to a live batch. A new batch must expire after the current step.
3. An account's balance may never pass its credit limit. An account on HOLD takes no new order. A credit limit may not be set below the balance.
4. An OPEN order may be shipped or cancelled and a SHIPPED order may be returned; nothing leaves CANCELLED or RETURNED. A batch is recalled once.
5. The credit note of a return equals the order's total.
6. A request_id that was already processed is refused: nothing happens twice.
A request that names an account, order or batch that does not exist, or that gives a new order or batch an id that is already taken, is refused too.

A reply that is not accepted comes back to you with the reason, and you may reply again to the same request.
