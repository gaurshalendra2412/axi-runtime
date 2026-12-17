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

