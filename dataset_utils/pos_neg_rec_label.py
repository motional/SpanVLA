"""Sample labels shared by NAVSIM v1/v2 exports and training readers."""

_LABELS = {
    "positive": "positive",
    "positive-sample": "positive",
    "negative": "negative",
    "negative-sample": "negative",
    "recover": "recovery",
    "recover-sample": "recovery",
    "recovery-sample": "recovery",
    "recovery": "recovery",
}


def sample_label(record):
    """Normalize the record's label or tag."""
    labels = set()
    for key in ("label", "tag"):
        value = record.get(key)
        if value is None:
            continue
        if value not in _LABELS:
            raise ValueError(f"Unknown sample {key}: {value!r}")
        labels.add(_LABELS[value])
    if len(labels) > 1:
        raise ValueError("Conflicting sample label and tag")
    return labels.pop() if labels else "positive"
