# AI Agent — Pleximus Inc. Hackathon (FAMT Ratnagiri)

A simple terminal AI agent built with the Google Gemini API. It understands a
natural-language request, decides which tool to call, runs that tool in plain
Python, and replies using the tool's result.

## How it works

```
User types a message
        ↓
Gemini reads the message and decides if a tool is needed
        ↓
If yes: Python runs the matching function in tools.py
        ↓
The tool's result is sent back to Gemini
        ↓
Gemini writes the final natural-language reply
```

No LangChain, no web framework, no database — just the official `google-genai`
SDK's function-calling feature plus four plain Python functions.

## Tools

| Tool | What it does |
|---|---|
| `calculate` | Safe arithmetic (+, -, *, /, %, **, parentheses) — no `eval()` |
| `get_weather` | Current weather for a supported Indian city (Open-Meteo, no key) |
| `text_utility` | word count, char count, reverse, uppercase, lowercase, sentence count |
| `convert_currency` | Currency conversion (Frankfurter API, no key) |

Supported cities for weather: Mumbai, Ratnagiri, Pune, Delhi, Bangalore/Bengaluru,
Hyderabad, Chennai, Kolkata.

## Project structure

```
project/
├── main.py            # Agent loop: Gemini <-> tool execution
├── tools.py            # The four tools, pure Python
├── requirements.txt
├── .env.example        # Copy to .env and add your key
├── .gitignore
└── README.md
```

## Setup

1. **Get a Gemini API key** (free): go to https://aistudio.google.com/apikey,
   sign in, and click "Create API Key".

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add your API key:**
   ```bash
   cp .env.example .env
   ```
   Then open `.env` and replace `your_key_here` with your actual key:
   ```
   GEMINI_API_KEY=AIza...
   ```
   `.env` is git-ignored — it will never be committed.

4. **Run the agent:**
   ```bash
   python main.py
   ```

## Example interaction

```
You: Calculate 25 * 48

Agent:
25 × 48 = 1200

You: What's the weather in Mumbai?

Agent:
Currently in Mumbai: 29.4°C, wind speed 12.3 km/h.

You: Convert 100 USD to INR

Agent:
100 USD = 8342.5 INR (based on the current exchange rate)

You: Count the words in "Hello, this is my AI agent"

Agent:
There are 6 words.
```

Type `quit` or `exit` to end the session.

## Test checklist (for the demo)

**Calculator**
- `Calculate 25 * 48` → 1200
- `What is 10 / 0` → clear "cannot divide by zero" message, no crash
- `Calculate 2 ** 10` → 1024
- `Calculate banana + 5` → clear invalid-expression message

**Weather**
- `What's the weather in Ratnagiri?` → temperature + wind speed
- `Weather in Atlantis` → clear unsupported-city message, no crash

**Text utility**
- `How many words are in "Hello, this is my AI agent"` → 6
- `Reverse the text hello world` → "dlrow olleh"
- `Convert this to uppercase: hello` → "HELLO"

**Currency**
- `Convert 100 USD to INR` → converted amount + rate
- `Convert 50 XYZ to INR` → clear invalid-currency message, no crash

**Conversation (no tool)**
- `Hi, how are you?` → plain reply, no tool call logged

## Notes

- Debug logs (`Gemini requested tool: ...`, `Arguments: ...`, `Tool result: ...`)
  print to the terminal for every tool call, but the API key is never logged
  or printed anywhere.
- Model used: `gemini-2.5-flash` (current free-tier Gemini Flash model with
  reliable function-calling support).
