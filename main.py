"""
main.py

A simple terminal AI agent powered by Gemini function/tool calling.

Flow:
    User types a message
        -> Gemini decides whether a tool is needed, and which one
        -> if a tool is needed, Python runs it (tools.py)
        -> the tool's result is sent back to Gemini
        -> Gemini writes the final natural-language reply

Run with:  python main.py
"""

import os
import sys

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import calculate, get_weather, text_utility, convert_currency

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

load_dotenv()

API_KEY = os.environ.get("GEMINI_API_KEY")
if not API_KEY:
    print("Error: GEMINI_API_KEY not found. Create a .env file (see .env.example).")
    sys.exit(1)

# Flash is the recommended free-tier model: fast, reliable tool calling.
MODEL_NAME = "gemini-2.5-flash"

client = genai.Client(api_key=API_KEY)

# Maps the tool name Gemini asks for -> the actual Python function to run.
AVAILABLE_TOOLS = {
    "calculate": calculate,
    "get_weather": get_weather,
    "text_utility": text_utility,
    "convert_currency": convert_currency,
}

SYSTEM_INSTRUCTION = (
    "You are ToolMind, a helpful assistant with access to four tools: "
    "calculate, get_weather, text_utility, and convert_currency. Use a tool "
    "only when the user's request clearly needs it. Some requests require "
    "combining information from more than one tool -- for example, checking "
    "the weather in a city AND converting a currency amount, or comparing "
    "the weather in two different cities. In those cases, call every tool "
    "you need (you may call multiple tools, or the same tool more than "
    "once, before giving your final answer). Base your final answer only "
    "on the actual results the tools returned -- never invent or assume a "
    "number, city, or rate you didn't get from a tool. When a request "
    "involved more than one tool, synthesize the results into one clear, "
    "practical answer or recommendation rather than just listing the raw "
    "outputs back to the user. For general conversation or questions that "
    "don't need a tool, just answer directly."
)

# We pass the plain Python functions as tools (the SDK builds their schemas
# automatically from type hints + docstrings) but disable automatic function
# calling so our own loop can log every step and handle every failure mode.
config = types.GenerateContentConfig(
    system_instruction=SYSTEM_INSTRUCTION,
    tools=[calculate, get_weather, text_utility, convert_currency],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)

MAX_TOOL_HOPS = 5  # safety cap so a runaway tool-call chain can't loop forever


# ---------------------------------------------------------------------------
# Tool execution
# ---------------------------------------------------------------------------


def run_tool(function_name: str, args: dict) -> str:
    """Executes the requested tool and always returns a string, never raises."""
    tool_fn = AVAILABLE_TOOLS.get(function_name)
    if tool_fn is None:
        return f"Error: unknown tool '{function_name}'."
    try:
        return str(tool_fn(**args))
    except TypeError as exc:
        return f"Error: missing or invalid arguments for '{function_name}' ({exc})."
    except Exception as exc:  # tools already catch their own errors; this is a final net
        return f"Error: tool '{function_name}' failed unexpectedly ({exc})."


# ---------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------


def ask_agent(user_message: str, history: list):
    """Sends the user's message to Gemini, executes any requested tool(s),
    and returns Gemini's final natural-language reply.

    Returns:
        A tuple (reply_text, tool_calls) where tool_calls is a list of
        {"tool": name, "arguments": args, "result": result} dicts recording
        every tool Gemini invoked during this turn (empty list if none).
    """
    tool_calls_log = []

    history.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

    try:
        response = client.models.generate_content(
            model=MODEL_NAME, contents=history, config=config
        )
    except Exception as exc:
        return f"Error: Gemini API request failed ({exc}).", tool_calls_log

    for _ in range(MAX_TOOL_HOPS):
        function_calls = response.function_calls

        if not function_calls:
            # No tool needed -- Gemini answered directly.
            if not response.text:
                return "Error: Gemini returned an empty response.", tool_calls_log
            # Keep this final answer in history so the next turn's
            # conversation shape stays valid (tool response must be
            # followed by a model turn before any new user turn).
            history.append(response.candidates[0].content)
            return response.text, tool_calls_log

        # Keep the model's function-call turn in the conversation.
        model_call_content = response.candidates[0].content
        history.append(model_call_content)

        # Execute every requested tool call and collect the results.
        response_parts = []
        for call in function_calls:
            fn_name = call.name
            fn_args = dict(call.args) if call.args else {}

            print(f"Gemini requested tool: {fn_name}")
            print(f"Arguments: {fn_args}")

            tool_result = run_tool(fn_name, fn_args)
            print(f"Tool result: {tool_result}")

            tool_calls_log.append(
                {"tool": fn_name, "arguments": fn_args, "result": tool_result}
            )

            response_parts.append(
                types.Part.from_function_response(
                    name=fn_name,
                    response={"result": tool_result},
                )
            )

        history.append(types.Content(role="tool", parts=response_parts))

        try:
            response = client.models.generate_content(
                model=MODEL_NAME, contents=history, config=config
            )
        except Exception as exc:
            return f"Error: Gemini API request failed after tool call ({exc}).", tool_calls_log

    return "Error: too many chained tool calls -- stopping to avoid a loop.", tool_calls_log


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    print("AI Agent ready (Pleximus Hackathon build). Type 'quit' or 'exit' to stop.\n")
    history = []

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        reply, _tool_calls = ask_agent(user_input, history)
        print(f"\nAgent:\n{reply}\n")


if __name__ == "__main__":
    main()