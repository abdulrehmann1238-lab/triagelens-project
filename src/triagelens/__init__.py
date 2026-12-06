"""TriageLens — Explainable static malware triage pipeline for Windows PE files.

Safety Notice:
    TriageLens is a defensive, static-only analysis tool. It reads files strictly
    in binary mode and never executes, loads as code, or imports analyzed samples.
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
