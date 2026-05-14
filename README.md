# TaskMeister – Sprint 1: Smart Query Input with Policy Guard

## Project Structure

```
taskmeister/
├── policies/
│   └── country_policies.json   # Legal rules per European country
├── outputs/
│   └── parsed_queries.json     # Auto-created; stores all valid parsed results
├── policy_guard.py             # Filtration layer (sits between user & LLM)
├── intent_parser.py            # GPT-4 intent extraction
├── main.py                     # Entry point
└── requirements.txt
```

## How It Works

```
User Prompt + Country Code
      ↓
Policy Guard  ──► BLOCKED  → Rejected, not sent to LLM
      ↓          WARNING  → User asked to confirm
      ↓ ALLOWED
      ↓
GPT-4 Intent Parser
      ↓
Save structured JSON to outputs/parsed_queries.json
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Set your OpenAI API key:
   ```bash
   # Windows
   set OPENAI_API_KEY=your_key_here

   # Mac/Linux
   export OPENAI_API_KEY=your_key_here
   ```

3. Run:
   ```bash
   python main.py
   ```

## Supported Countries

| Code | Country     |
|------|-------------|
| DE   | Germany     |
| NL   | Netherlands |
| FR   | France      |
| AT   | Austria     |
| CH   | Switzerland |
| ES   | Spain       |
| IT   | Italy       |
| PL   | Poland      |

## Adding a New Country

Edit `policies/country_policies.json` and add an entry:

```json
"PT": {
  "country": "Portugal",
  "blocked_services": ["hard drugs", "weapons", ...],
  "warnings": ["cannabis", ...],
  "notes": "..."
}
```

## Output Format (parsed_queries.json)

```json
[
  {
    "timestamp": "2026-05-14T10:30:00Z",
    "raw_prompt": "I need a plumber in Berlin urgently",
    "country_code": "DE",
    "policy_status": "allowed",
    "parsed_intent": {
      "service_type": "plumber",
      "location": "Berlin",
      "country_code": "DE",
      "budget": null,
      "urgency": "immediate",
      "additional_requirements": null,
      "language_detected": "en"
    }
  }
]
```
