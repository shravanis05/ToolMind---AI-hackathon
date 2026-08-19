"""
tools.py

Pure Python tool functions for the hackathon AI agent.

Each function below is passed directly to the Gemini SDK as a "tool".
Gemini reads the function's type hints and docstring to figure out
what the tool does and what arguments it needs -- we never hand-write
a JSON schema.

Every function returns a plain string (success message or a clear
"Error: ..." message). None of them ever raise -- they catch their own
failures so the agent loop in main.py never crashes.
"""

import ast
import operator
import re

import requests


# ---------------------------------------------------------------------------
# 1. CALCULATOR
# ---------------------------------------------------------------------------

# Only these operators are allowed. This is what makes the calculator safe:
# we walk a parsed expression tree ourselves instead of using eval().
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,  # unary minus, e.g. -5
    ast.UAdd: operator.pos,  # unary plus, e.g. +5
}


def _eval_node(node):
    """Recursively evaluates a parsed AST node, allowing only safe math operators."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("Only numbers are allowed in the expression.")

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Operator '{op_type.__name__}' is not supported.")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if op_type is ast.Div and right == 0:
            raise ZeroDivisionError("Cannot divide by zero.")
        if op_type is ast.Mod and right == 0:
            raise ZeroDivisionError("Cannot perform modulo by zero.")
        return _ALLOWED_OPERATORS[op_type](left, right)

    if isinstance(node, ast.UnaryOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_OPERATORS:
            raise ValueError(f"Operator '{op_type.__name__}' is not supported.")
        return _ALLOWED_OPERATORS[op_type](_eval_node(node.operand))

    raise ValueError("Invalid or unsupported expression.")


def calculate(expression: str) -> str:
    """Safely evaluates a basic arithmetic expression.

    Supports addition, subtraction, multiplication, division, modulo (%),
    powers (**), parentheses, and decimals. Does not use eval().

    Args:
        expression: The math expression to evaluate, e.g. "25 * 48" or "(10 + 2) / 4".
    """
    if not expression or not expression.strip():
        return "Error: no expression was provided."

    try:
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return f"{expression.strip()} = {result}"
    except ZeroDivisionError as exc:
        return f"Error: {exc}"
    except (SyntaxError, ValueError, TypeError):
        return f"Error: '{expression}' is not a valid arithmetic expression."
    except Exception as exc:  # final safety net, should rarely trigger
        return f"Error: could not evaluate expression ({exc})."


# ---------------------------------------------------------------------------
# 2. WEATHER LOOKUP
# ---------------------------------------------------------------------------

CITY_COORDINATES = {
    "mumbai": (19.0760, 72.8777),
    "ratnagiri": (16.9902, 73.3120),
    "pune": (18.5204, 73.8567),
    "delhi": (28.7041, 77.1025),
    "bangalore": (12.9716, 77.5946),
    "bengaluru": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867),
    "chennai": (13.0827, 80.2707),
    "kolkata": (22.5726, 88.3639),
}


def get_weather(city: str) -> str:
    """Gets the current weather for a supported Indian city using Open-Meteo (no API key needed).

    Args:
        city: Name of the city, e.g. "Mumbai" or "Ratnagiri".
    """
    if not city or not city.strip():
        return "Error: no city was provided."

    key = city.strip().lower()
    if key not in CITY_COORDINATES:
        supported = ", ".join(sorted({c.title() for c in CITY_COORDINATES}))
        return f"Error: '{city}' is not a supported city. Supported cities: {supported}."

    lat, lon = CITY_COORDINATES[key]
    url = "https://api.open-meteo.com/v1/forecast"
    params = {"latitude": lat, "longitude": lon, "current_weather": "true"}

    try:
        response = requests.get(url, params=params, timeout=8)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.Timeout:
        return "Error: weather service timed out. Please try again."
    except requests.exceptions.RequestException as exc:
        return f"Error: could not reach weather service ({exc})."
    except ValueError:
        return "Error: weather service returned an invalid response."

    current = data.get("current_weather")
    if not current or "temperature" not in current:
        return "Error: weather service returned unexpected or incomplete data."

    temp = current.get("temperature")
    wind = current.get("windspeed")
    return f"Currently in {city.strip().title()}: {temp}°C, wind speed {wind} km/h."


# ---------------------------------------------------------------------------
# 3. TEXT UTILITY
# ---------------------------------------------------------------------------

_VALID_OPERATIONS = (
    "word_count",
    "char_count",
    "reverse",
    "uppercase",
    "lowercase",
    "sentence_count",
)


def text_utility(text: str, operation: str) -> str:
    """Performs a text operation on the given text.

    Args:
        text: The input text to operate on.
        operation: One of "word_count", "char_count", "reverse", "uppercase",
            "lowercase", or "sentence_count".
    """
    if text is None or text == "":
        return "Error: no text was provided."
    if not operation or not operation.strip():
        return "Error: no operation was specified."

    op = operation.strip().lower()

    if op == "word_count":
        return f"There are {len(text.split())} words."
    if op == "char_count":
        return f"There are {len(text)} characters."
    if op == "reverse":
        return f"Reversed: {text[::-1]}"
    if op == "uppercase":
        return f"Uppercase: {text.upper()}"
    if op == "lowercase":
        return f"Lowercase: {text.lower()}"
    if op == "sentence_count":
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        return f"There are {len(sentences)} sentences."

    return (
        f"Error: '{operation}' is not a supported operation. "
        f"Use one of: {', '.join(_VALID_OPERATIONS)}."
    )


# ---------------------------------------------------------------------------
# 4. CURRENCY CONVERTER
# ---------------------------------------------------------------------------


def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Converts an amount from one currency to another using the Frankfurter API (no API key needed).

    Args:
        amount: The numeric amount to convert.
        from_currency: 3-letter source currency code, e.g. "USD".
        to_currency: 3-letter target currency code, e.g. "INR".
    """
    if amount is None:
        return "Error: no amount was provided."
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return "Error: amount must be a number."
    if amount < 0:
        return "Error: amount cannot be negative."
    if not from_currency or not to_currency:
        return "Error: both source and target currency codes are required."

    from_cur = from_currency.strip().upper()
    to_cur = to_currency.strip().upper()

    url = "https://api.frankfurter.dev/v1/latest"
    params = {"from": from_cur, "to": to_cur}

    try:
        response = requests.get(url, params=params, timeout=8)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.Timeout:
        return "Error: currency service timed out. Please try again."
    except requests.exceptions.RequestException as exc:
        return f"Error: could not reach currency service ({exc})."
    except ValueError:
        return "Error: currency service returned an invalid response."

    rates = data.get("rates")
    if not rates or to_cur not in rates:
        return f"Error: could not get an exchange rate for {from_cur} to {to_cur}. Check the currency codes."

    rate = rates[to_cur]
    converted = round(amount * rate, 2)
    return f"{amount} {from_cur} = {converted} {to_cur} (rate: 1 {from_cur} = {rate} {to_cur})"
