"""Pipeline stages: probe -> sample -> filter -> score -> select -> export.

Each stage reads its inputs from and writes its results to the per-video work directory,
so later stages can be re-run without repeating earlier ones.
"""
