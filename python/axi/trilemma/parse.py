"""The one parser of a model's reply, shared by all three arms (arms.py calls `parse_reply` and nothing else to read a reply).

A reply is accepted only if it is exactly one JSON object and nothing else: no code fence, no text before or after it (white space around it is allowed), no
repeated key, no NaN or Infinity, every field of the grammar present with its exact type (`ops.form_error`: a float is not an int, a bool is not an int), and
`request_id` equal to the id of the request it answers. Otherwise it is not accepted and the reason is given back to the model.

`reply_schema()` is the JSON schema of the grammar, the same for every arm; it is what a backend hands to the engine's constrained decoding. The parser does not
rely on it: a reply is checked the same way whether or not the engine was constrained.
"""
import json

from .ops import FIELDS, form_error

_JSON_TYPES = {str: "string", int: "integer"}


def _no_repeated_key(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("repeated key " + key)
        out[key] = value
    return out


def _not_a_number(name):
    raise ValueError("not a JSON number: " + name)


def parse_reply(text, request_id):
    """-> (op, "") for an accepted reply, (None, reason) otherwise."""
    if not isinstance(text, str) or not text.strip(" \t\r\n"):
        return None, "the reply is empty"
    body = text.strip(" \t\r\n")
    if not body.startswith("{"):
        return None, "the reply is not one JSON object (no text, no code fence)"
    try:
        op = json.loads(body, object_pairs_hook=_no_repeated_key, parse_constant=_not_a_number)
    except (ValueError, RecursionError) as e:
        return None, "the reply is not valid JSON: " + str(e)[:60]
    err = form_error(op)
    if err:
        return None, err
    if op["request_id"] != request_id:
        return None, "request_id is not the id of this request"
    return op, ""


def reply_schema():
    """The grammar as a JSON schema (one object per operation, every field required, no other field)."""
    variants = []
    for kind, fields in FIELDS.items():
        props = {"op": {"const": kind}, "request_id": {"type": "string"}}
        for name, typ in fields.items():
            props[name] = {"type": _JSON_TYPES[typ]}
        if kind == "refuse":
            props["reason"]["maxLength"] = 80
        variants.append({"type": "object", "properties": props, "required": sorted(props), "additionalProperties": False})
    return {"oneOf": variants}
