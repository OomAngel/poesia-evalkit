"""PoesIA evaluation kit: one core that runs on an open-source stack and on Azure + Databricks.

The core (``evalkit.core``) holds what both stacks share: the table rules, the agent loop, the SQL guard
and the scoring. It talks to the outside only through the ports in ``evalkit.ports``. Adapters implement
the ports per stack (``evalkit.adapters.oss``, ``evalkit.adapters.azure_dbx``), and a profile
(``evalkit/profiles/<name>.toml``) says which adapter fills each port. The core never imports an adapter.
Decision record: docs/INFRASTRUCTURE_DECISIONS.md section 12; research basis: workspace-governance
research/reports/Open source and paid stack split.md.
"""
