"""select: choose frames by count (best N) or threshold (all good), with diversity rules.

Diversity rules shared by both modes: per-scene caps, minimum time spacing, and
de-duplication by CLIP embedding similarity (MMR).
"""
