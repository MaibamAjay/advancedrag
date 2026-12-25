"""Input guardrails for chat questions.

prompt validation -> secrets (detect-secrets) -> PII (Presidio) -> injection (Prompt Guard 2)
-> topical check.
"""
