"""Exact overnight checkpoint IDs, kept outside the files hashed by checkpoint.

Only bridge revisions with identical overnight scoring, search and trial data.
Any further engine edit disables the bridge until compatibility is rechecked.
"""

# 0b2d67a (default only) and fc67919 (default and bounded cache).
LEGACY_DEFAULT_ENGINE = "8dc33bf3be9146f76bd850cffd3427090ae084bae68114f1bac95b45de94cb81"
BOUNDED_CACHE_ENGINE = "95bac0fe9bd7124f60d43f05820fbd3e7771300ff6941d53dfe6ce16bf8baf68"
TUNE_FALLBACK_ENGINE = "f5b6549865716f440e1e038c9f26e18132651b909d6a79913b5688839ac20af6"
