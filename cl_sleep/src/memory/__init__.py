"""
Memory buffers (short-term and long-term) will live here.

Only Wake does not use them. Kept as an empty package so that adding
`short_term.py` and `long_term.py` later only requires importing them
from the phases that consume them (NREM, REM).
"""
