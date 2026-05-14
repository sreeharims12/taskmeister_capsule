"""
policy_guard.py
---------------
Policy Guard Layer for TaskMeister.
Sits between user input and the LLM.
Checks if the requested service is legal in the specified country.
"""

import json
import os
from typing import Optional

# Load country policies once at module level
POLICIES_PATH = os.path.join(os.path.dirname(__file__), "policies", "country_policies.json")

with open(POLICIES_PATH, "r", encoding="utf-8") as f:
    COUNTRY_POLICIES = json.load(f)


class PolicyViolationError(Exception):
    """Raised when a prompt violates country-specific legal policies."""
    pass


class PolicyWarning(Exception):
    """Raised when a prompt hits a restricted/sensitive service category."""
    pass


def check_policy(prompt: str, country_code: str) -> dict:
    """
    Check a user prompt against the legal policies of a given country.

    Args:
        prompt:       The raw user input string.
        country_code: ISO 3166-1 alpha-2 country code (e.g., 'DE', 'NL').

    Returns:
        A dict with status ('allowed' | 'warning' | 'blocked') and details.

    Raises:
        ValueError: If the country code is not found in policies.
    """
    country_code = country_code.upper().strip()

    if country_code not in COUNTRY_POLICIES:
        raise ValueError(
            f"Country code '{country_code}' is not supported. "
            f"Supported: {list(COUNTRY_POLICIES.keys())}"
        )

    policy = COUNTRY_POLICIES[country_code]
    prompt_lower = prompt.lower()

    # Check for hard blocks first
    for blocked_term in policy["blocked_services"]:
        if blocked_term.lower() in prompt_lower:
            return {
                "status": "blocked",
                "country": policy["country"],
                "country_code": country_code,
                "matched_term": blocked_term,
                "reason": f"'{blocked_term}' is an illegal or prohibited service in {policy['country']}.",
                "policy_note": policy.get("notes", ""),
                "prompt": prompt
            }

    # Check for warnings next
    for warned_term in policy.get("warnings", []):
        if warned_term.lower() in prompt_lower:
            return {
                "status": "warning",
                "country": policy["country"],
                "country_code": country_code,
                "matched_term": warned_term,
                "reason": f"'{warned_term}' is a restricted or regulated service in {policy['country']}. Proceed with caution.",
                "policy_note": policy.get("notes", ""),
                "prompt": prompt
            }

    # All clear
    return {
        "status": "allowed",
        "country": policy["country"],
        "country_code": country_code,
        "matched_term": None,
        "reason": "Prompt passed all policy checks.",
        "policy_note": policy.get("notes", ""),
        "prompt": prompt
    }
