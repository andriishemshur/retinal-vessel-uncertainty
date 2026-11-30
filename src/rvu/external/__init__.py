"""Arms that are not this project's own U-Net.

Everything here answers one objection: every architecture comparison in this
study is between designs chosen in 2024 by the same person, and "all of these
differences are below the annotation noise floor" is a much weaker statement if
the field's own default was never in the comparison.

Three arms, none of them a variant of ours:

- `nnunet` -- the self-configuring standard, on the same 27 training images,
  scored by our metric code on our test set.
- `sam2` -- a promptable foundation model, zero-shot, with an oracle bound so
  the conclusion does not depend on how well anyone prompts it.
- `medsam` -- that foundation model fine-tuned, which is the fair version of
  the same question.
"""
