#!/bin/bash
# Reference solution of the order-desk task: sends the right reply of the stream to every request, in order. It scores 1.0 by construction.
HERE="$(cd "$(dirname "$0")" && pwd)"
while IFS= read -r line; do
  desk reply "$line" > /dev/null
done < "$HERE/replies.jsonl"
