"""Vendored pTNAS core (search spaces, pTProxy, EA, successive halving).

Copied from pTNAS (github.com/NLGithubWP/pTNAS, commit 32e0225). Only the
imports were changed (relative imports; a local ``TaskType`` replaces the one
from relbench) and ``TableData`` keeps its materialized train dataset. Engine
glue lives one level up, in ``neurdbrt.model.ptnas``.
"""
