"""
main.py
-------
TaskMeister - Sprint 1: Smart Query Input with Policy Guard Layer

Flow:
  User Prompt + Country Code
        ↓
  Policy Guard (country_policies.json)
        ↓ BLOCKED → Print error, stop
        ↓ WARNING → Notify user, ask to confirm
        ↓ ALLOWED
        ↓
  GPT-4 Intent Parser
        ↓
  Save structured result to outputs/parsed_queries.json
"""

import json
import os
from datetime import datetime

from policy_guard import check_policy
from intent_parser import parse_intent

OUTPUTS_PATH = os.path.join(os.path.dirname(__file__), "outputs", "parsed_queries.json")


def load_existing_outputs() -> list:
    """Load previously saved parsed queries from the JSON file."""
    if os.path.exists(OUTPUTS_PATH) and os.path.getsize(OUTPUTS_PATH) > 0:
        with open(OUTPUTS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []


def save_output(entry: dict):
    """Append a new parsed query result to the outputs JSON file."""
    records = load_existing_outputs()
    records.append(entry)
    with open(OUTPUTS_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"\n✅ Result saved to: {OUTPUTS_PATH}")


def run(prompt: str, country_code: str):
    """
    Main pipeline: Policy Check → Intent Parse → Save.

    Args:
        prompt:       The user's service request in natural language.
        country_code: ISO 3166-1 alpha-2 code (e.g., 'DE', 'NL', 'FR').
    """
    print(f"\n{'='*55}")
    print(f"  TaskMeister - Policy Guard + Intent Parser")
    print(f"{'='*55}")
    print(f"  Country : {country_code.upper()}")
    print(f"  Prompt  : {prompt}")
    print(f"{'='*55}\n")

    # ── Step 0: Local Toxic Classifier ───────────────────────
    from toxic_classifier import screen_prompt
    print("🛡️  Running local toxicity screen...")
    screen_result = screen_prompt(prompt)
    print(f"   Confidence of harm : {screen_result['confidence'] * 100:.1f}%")

    if screen_result["recommendation"] == "block":
        print(f"\n🚫 BLOCKED by local classifier — Harmful intent detected.")
        print(f"   Confidence : {screen_result['confidence'] * 100:.1f}%")
        print(f"   This prompt was blocked locally and never sent to any API.")
        return

    print("✅ Local screen passed.\n")

    # ── Step 1: Policy Guard ──────────────────────────────────
    print("🔍 Running policy check...")
    try:
        policy_result = check_policy(prompt, country_code)
    except ValueError as e:
        print(f"❌ Error: {e}")
        return

    if policy_result["status"] == "blocked":
        print(f"\n🚫 BLOCKED — Policy Violation")
        print(f"   Understood as : {policy_result.get('interpreted_as', 'N/A')}\n")
        print(f"   Reason        : {policy_result['reason']}")
        print(f"   Policy Note   : {policy_result['policy_note']}")
        print(f"\n   This prompt has been rejected and will NOT be sent to the LLM.")
        return

    if policy_result["status"] == "warning":
        print(f"\n⚠️  WARNING — Restricted Service")
        print(f"   Understood as : {policy_result.get('interpreted_as', 'N/A')}\n")
        print(f"   Reason        : {policy_result['reason']}")
        print(f"   Policy Note   : {policy_result['policy_note']}")
        confirm = input("\n   Do you want to proceed anyway? (yes/no): ").strip().lower()
        if confirm != "yes":
            print("\n   Request cancelled by user.")
            return
        print("   Proceeding with caution...\n")

    if policy_result["status"] == "allowed":
        print(f"✅ Policy check passed.")
        print(f"   Understood as : {policy_result.get('interpreted_as', 'N/A')}\n")

    # ── Step 2: GPT-4 Intent Parsing ─────────────────────────
    print("🤖 Sending to GPT-4 for intent parsing...")
    try:
        parsed_intent = parse_intent(prompt, country_code)
    except json.JSONDecodeError:
        print("❌ GPT-4 returned invalid JSON. Please try again.")
        return
    except Exception as e:
        print(f"❌ GPT-4 error: {e}")
        return

    print("\n📦 Parsed Intent:")
    print(json.dumps(parsed_intent, indent=2, ensure_ascii=False))

    # ── Step 3: Save to JSON ──────────────────────────────────
    output_entry = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "raw_prompt": prompt,
        "country_code": country_code.upper(),
        "policy_status": policy_result["status"],
        "parsed_intent": parsed_intent
    }
    save_output(output_entry)


# ── CLI Entry Point ───────────────────────────────────────────
if __name__ == "__main__":
    print("\n🌍 TaskMeister - Smart Query Input (Sprint 1)")
    print("   Policy Guard + GPT-4 Intent Parser\n")

    country = input("Enter country code (e.g., DE, NL, FR, ES): ").strip()
    prompt  = input("Enter your service request: ").strip()

    if not country or not prompt:
        print("❌ Country code and prompt are required.")
    else:
        run(prompt, country)
