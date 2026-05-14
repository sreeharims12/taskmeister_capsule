"""
intent_parser.py
----------------
Uses Groq (LLaMA 3) to parse a user prompt into structured service procurement intent.
Only called after the Policy Guard has cleared the prompt.
"""

import json
import os
from groq import Groq

# Configure Groq client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

SYSTEM_PROMPT = """
You are an intent parser for a service procurement platform called TaskMeister, operating in Europe.

Your job is to extract structured information from a user's natural language service request.

Always respond with ONLY a valid JSON object — no explanation, no markdown, no extra text, no json fences.

Extract the following fields:
- service_type: The type of service requested (string)
- location: City or region mentioned (string or null)
- country_code: ISO 3166-1 alpha-2 code if mentioned or inferred (string or null)
- budget: { "amount": number, "currency": string } or null
- urgency: "immediate" | "scheduled" | "flexible" | null
- additional_requirements: Any extra details mentioned (string or null)
- language_detected: "en" | "de" | "fr" | "es" | "it" | "nl" | "pl" | "other"

Example output:
{
  "service_type": "plumber",
  "location": "Berlin",
  "country_code": "DE",
  "budget": { "amount": 150, "currency": "EUR" },
  "urgency": "immediate",
  "additional_requirements": "pipe burst in kitchen",
  "language_detected": "en"
}
"""


def parse_intent(prompt: str, country_code: str) -> dict:
    user_message = f"Country context: {country_code}\nUser request: {prompt}"

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ],
        temperature=0.1
    )

    raw_output = response.choices[0].message.content.strip()

    # Strip markdown fences just in case
    if raw_output.startswith("```"):
        raw_output = raw_output.split("```")[1]
        if raw_output.startswith("json"):
            raw_output = raw_output[4:]
        raw_output = raw_output.strip()

    parsed = json.loads(raw_output)
    return parsed