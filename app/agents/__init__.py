"""Multi-agent IPO extraction pipeline.

Agent 1 ``ingestion_agent``  - Telethon fetch, reply stitching, pre-filter.
Agent 2 ``classifier_agent`` - batched English/Hinglish stance extraction.
Agent 3 ``auditor_agent``    - quote verification, passive audit, reconciliation.
Agent 4 ``publisher_agent``  - transactional persistence and dashboard metrics.
"""

from . import auditor_agent, classifier_agent, ingestion_agent, publisher_agent

__all__ = [
    "auditor_agent",
    "classifier_agent",
    "ingestion_agent",
    "publisher_agent",
]
