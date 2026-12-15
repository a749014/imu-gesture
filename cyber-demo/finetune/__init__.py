"""Head-only fine-tuning for the cyber-demo gesture models.

The package is deliberately layered:

* :mod:`finetune.source` is the only layer that knows the feature CSV layout.
* Each ``finetune.models.*`` module reuses the inference adapter's own
  preprocessing, so fine-tuning and deployment always share one input recipe.
* :mod:`finetune.storage` and :mod:`finetune.json_policy` own the backup and
  ``models.json`` side effects.

The public entry point is :func:`finetune.adjust.adjust`.
"""

__all__ = []
