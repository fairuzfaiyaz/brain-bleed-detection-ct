"""Multi-label detection of intracranial hemorrhage on head CT slices."""

# "any" comes first; the five subtypes follow. This order is the model's output order.
CLASSES = [
    "any",
    "epidural",
    "intraparenchymal",
    "intraventricular",
    "subarachnoid",
    "subdural",
]
