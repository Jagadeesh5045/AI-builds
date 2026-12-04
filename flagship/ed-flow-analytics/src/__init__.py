"""ED Flow Analytics.

A production-style health analytics pipeline: synthetic Emergency
Department attendances, ETL with data-quality quarantine into SQLite,
SQL analytics on four-hour wait breaches, a gradient boosting breach
risk model with plain-English reasons, and a grounded briefing whose
numbers are all re-checked against the warehouse before it is trusted.
"""

__all__ = ["generate", "etl", "analytics", "model", "briefing"]
