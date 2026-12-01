"""Custom domain and security exception hierarchy."""

from __future__ import annotations


class DisasterResponseError(Exception):
    """Base exception for all disaster response system failures."""


class SecurityValidationError(DisasterResponseError):
    """Raised when an upload, path, or input fails a security policy check."""


class IngestionError(DisasterResponseError):
    """Raised when video or GIS metadata cannot be ingested safely."""


class GeoreferenceError(DisasterResponseError):
    """Raised when camera projection or coordinate transformation fails."""


class AgentOutputError(DisasterResponseError):
    """Raised when an LLM output fails schema validation or contains unsafe content."""


class PlanningError(DisasterResponseError):
    """Raised when geospatial routing or resource allocation fails."""


class RateLimitExceededError(DisasterResponseError):
    """Raised when a client exceeds the configured API request quota."""
