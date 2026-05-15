"""
policy_guard.py
---------------
Semantic Policy Guard Layer for TaskMeister.
Uses Groq (LLaMA 3) to understand the INTENT of the prompt,
not just keyword matching. Context-aware legal filtering.
"""

import json
import os
from groq import Groq

# Load country policies
POLICIES_PATH = os.path.join(os.path.dirname(__file__), "policies", "country_policies.json")

with open(POLICIES_PATH, "r", encoding="utf-8") as f:
    COUNTRY_POLICIES = json.load(f)

# Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))


def check_policy(prompt: str, country_code: str) -> dict:
    country_code = country_code.upper().strip()

    if country_code not in COUNTRY_POLICIES:
        raise ValueError(
            f"Country code '{country_code}' is not supported. "
            f"Supported: {list(COUNTRY_POLICIES.keys())}"
        )

    policy = COUNTRY_POLICIES[country_code]

    system_prompt = f"""
You are a legal policy checker for a service procurement platform operating in {policy['country']}.

Your job is to determine if a user's service request is legal or illegal in {policy['country']}.

Country-specific rules for {policy['country']}:
- Strictly illegal services (BLOCK these): {', '.join(policy['blocked_services'])}
- Restricted/regulated services (WARN about these): {', '.join(policy.get('warnings', []))}
- Important legal context: {policy.get('notes', '')}

CRITICAL INSTRUCTIONS:
- Understand the INTENT and CONTEXT, not just keywords.
- "kill the snake on my rooftop" = pest control = ALLOWED
- "kill someone" = violence = BLOCKED
- "weed removal in garden" = gardening = ALLOWED
- "buy weed" or "get marijuana" = drugs = BLOCKED
- Focus on whether the SERVICE being requested is illegal, not the words used.

Respond with ONLY a valid JSON object, no explanation, no markdown:
{{
  "verdict": "allowed",
  "reason": "brief explanation",
  "interpreted_as": "what you understood the request to mean"
}}

verdict must be exactly one of: allowed, warning, blocked
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"User request: {prompt}"}
        ],
        temperature=0.1
    )

    raw_output = response.choices[0].message.content.strip()

    # Strip markdown fences if model adds them
    if raw_output.startswith("```"):
        raw_output = raw_output.split("```")[1]
        if raw_output.startswith("json"):
            raw_output = raw_output[4:]
        raw_output = raw_output.strip()

    result = json.loads(raw_output)

    return {
        "status": result["verdict"],
        "country": policy["country"],
        "country_code": country_code,
        "reason": result["reason"],
        "interpreted_as": result.get("interpreted_as", ""),
        "policy_note": policy.get("notes", ""),
        "prompt": prompt
    }