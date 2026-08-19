"""
ui.py
ToolMind — Pleximus AI Hackathon
Streamlit UI for the Gemini tool-calling agent.
"""

import streamlit as st
from collections import Counter


from main import ask_agent, MODEL_NAME, AVAILABLE_TOOLS


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="ToolMind",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# TOOL INFORMATION
# ============================================================

TOOLS = {
    "calculate": {
        "icon": "🧮",
        "name": "Calculator",
        "description": "Performs mathematical calculations",
    },
    "get_weather": {
        "icon": "🌤️",
        "name": "Weather",
        "description": "Gets live weather information",
    },
    "text_utility": {
        "icon": "🔤",
        "name": "Text Utility",
        "description": "Analyzes and transforms text",
    },
    "convert_currency": {
        "icon": "💱",
        "name": "Currency",
        "description": "Converts currencies using live rates",
    },
}


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    /* ---------- GENERAL ---------- */

    .block-container {
        max-width: 1200px;
        padding-top: 2rem;
        padding-bottom: 5rem;
    }

    /* ---------- SIDEBAR ---------- */

    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.18);
    }

    .sidebar-brand {
        font-size: 1.35rem;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }

    .sidebar-subtitle {
        font-size: 0.8rem;
        opacity: 0.65;
        margin-bottom: 1.5rem;
    }

    .tool-card {
        padding: 0.65rem 0;
        border-bottom: 1px solid rgba(128,128,128,0.12);
    }

    .tool-icon {
        font-size: 1.3rem;
        margin-bottom: 0.15rem;
    }

    .tool-name {
        font-weight: 600;
        font-size: 0.9rem;
    }

    .tool-description {
        font-size: 0.72rem;
        opacity: 0.6;
        line-height: 1.3;
    }

    /* ---------- HERO ---------- */

    .hero-label {
        font-size: 0.72rem;
        letter-spacing: 0.12em;
        font-weight: 600;
        opacity: 0.6;
        margin-bottom: 0.6rem;
    }

    .hero-title {
        font-size: 3.2rem;
        line-height: 1.05;
        font-weight: 750;
        margin: 0;
    }

    .hero-title span {
        color: #7c3aed;
    }

    .hero-description {
        max-width: 760px;
        font-size: 1.05rem;
        line-height: 1.65;
        opacity: 0.72;
        margin-top: 1rem;
    }

    .status-row {
        display: flex;
        gap: 0.6rem;
        margin-top: 1.3rem;
        margin-bottom: 2rem;
    }

    .status {
        padding: 0.4rem 0.75rem;
        border: 1px solid rgba(128,128,128,0.2);
        border-radius: 999px;
        font-size: 0.78rem;
    }

    .status-dot {
        display: inline-block;
        width: 7px;
        height: 7px;
        border-radius: 50%;
        background: #22c55e;
        margin-right: 5px;
    }

    /* ---------- WELCOME ---------- */

    .welcome-title {
        font-size: 1.35rem;
        font-weight: 650;
        margin-top: 2rem;
    }

    .welcome-text {
        opacity: 0.65;
        margin-top: 0.35rem;
        margin-bottom: 1.5rem;
    }

    /* ---------- EXAMPLE CARDS ---------- */

    .example-title {
        font-size: 0.75rem;
        font-weight: 650;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        opacity: 0.55;
        margin-bottom: 0.8rem;
    }

    .example-card {
        border: 1px solid rgba(128,128,128,0.2);
        border-radius: 12px;
        padding: 1rem;
        min-height: 155px;
        background: rgba(128,128,128,0.035);
    }

    .example-icon {
        font-size: 1.4rem;
        margin-bottom: 0.45rem;
    }

    .example-name {
        font-weight: 650;
        margin-bottom: 0.4rem;
    }

    .example-text {
        font-size: 0.78rem;
        line-height: 1.45;
        opacity: 0.65;
    }

    /* ---------- AGENT ACTIVITY ---------- */

    .activity-title {
        font-weight: 700;
        font-size: 1rem;
        margin-bottom: 0.3rem;
    }

    .activity-subtitle {
        font-size: 0.78rem;
        opacity: 0.6;
        margin-bottom: 1rem;
    }

    .activity-step {
        padding: 0.8rem;
        border: 1px solid rgba(128,128,128,0.16);
        border-radius: 10px;
        margin-bottom: 0.5rem;
    }

    .step-number {
        font-size: 0.7rem;
        opacity: 0.5;
        font-weight: 700;
    }

    .step-name {
        font-weight: 650;
        margin-left: 0.35rem;
    }

    .step-argument {
        font-size: 0.78rem;
        opacity: 0.65;
        margin-top: 0.25rem;
    }

    .step-result {
        font-size: 0.82rem;
        margin-top: 0.45rem;
    }

    /* ---------- RECOMMENDATION ---------- */

    .recommendation-header {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        opacity: 0.55;
        margin-bottom: 0.5rem;
    }

    /* ---------- CHAT ---------- */

    div[data-testid="stChatMessage"] {
        border-radius: 14px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

if "history" not in st.session_state:
    st.session_state.history = []

if "messages" not in st.session_state:
    st.session_state.messages = []

if "stats" not in st.session_state:
    st.session_state.stats = {
        "tool_usage": Counter(),
        "total_tool_calls": 0,
        "decisions": 0,
    }


def clear_chat():
    st.session_state.history = []
    st.session_state.messages = []
    st.session_state.stats = {
        "tool_usage": Counter(),
        "total_tool_calls": 0,
        "decisions": 0,
    }


def record_stats(tool_calls):
    for call in tool_calls:
        st.session_state.stats["tool_usage"][call["tool"]] += 1
        st.session_state.stats["total_tool_calls"] += 1

    if len(tool_calls) >= 2:
        st.session_state.stats["decisions"] += 1


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="sidebar-brand">⚡ ToolMind</div>
        <div class="sidebar-subtitle">
            AI Agent · Pleximus Hackathon
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.markdown("### Agent Tools")

    for tool_id, tool in TOOLS.items():

        st.markdown(
            f"""
            <div class="tool-card">
                <div class="tool-icon">{tool["icon"]}</div>
                <div class="tool-name">{tool["name"]}</div>
                <div class="tool-description">{tool["description"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown("### Session")

    stats = st.session_state.stats

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Tool Calls", stats["total_tool_calls"])

    with col2:
        st.metric("Decisions", stats["decisions"])

    if stats["tool_usage"]:
        st.caption("Tool usage")

        for tool_id, count in stats["tool_usage"].most_common():
            tool = TOOLS.get(
                tool_id,
                {"icon": "🔧", "name": tool_id},
            )

            st.write(
                f"{tool['icon']} {tool['name']} · **{count}**"
            )

    st.divider()

    st.markdown("### About")

    st.caption(
        "ToolMind demonstrates agentic AI: "
        "the model understands a request, selects the required "
        "tools, executes them, and synthesizes the results."
    )

    if st.button(
        "🗑️ Clear conversation",
        use_container_width=True,
    ):
        clear_chat()
        st.rerun()


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
    <div class="hero-label">
        PLEXIMUS AI HACKATHON · FAMT RATNAGIRI
    </div>

    <div class="hero-title">
        Meet <span>ToolMind</span>
    </div>

    <div class="hero-description">
        An AI agent that doesn't just answer questions.
        It understands your goal, chooses the right tools,
        executes real actions, and combines the results
        into a useful answer.
    </div>
    """,
    unsafe_allow_html=True,
)

# Native Streamlit status indicators
status1, status2, status3 = st.columns(3)

with status1:
    st.success("🟢 Agent Online")

with status2:
    st.info("⚡ Gemini")

with status3:
    st.info("🔧 4 Tools")
# ============================================================
# EXAMPLE PROMPTS
# ============================================================

if not st.session_state.messages:

    st.markdown("### What can I help you decide?")

    st.caption(
        "Give me a task in natural language. "
        "I'll decide which tools are needed and use them automatically."
    )

    st.markdown("#### Try an example")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 🧳 Trip Planner")
        st.caption(
            "I have ₹10,000 and want to travel to Pune. "
            "Check the weather, convert ₹10,000 to USD, "
            "and tell me whether the weather is suitable "
            "for outdoor activities."
        )

    with col2:
        st.markdown("### 🌤️ Compare")
        st.caption(
            "Compare the weather in Mumbai and Pune "
            "and tell me which is better for an outdoor event."
        )

    with col3:
        st.markdown("### 🧮 Calculate")
        st.caption(
            "Calculate 25 * 48 and explain the result."
        )

# ============================================================
# TOOL DISPLAY HELPERS
# ============================================================

def tool_label(tool_id):

    tool = TOOLS.get(
        tool_id,
        {
            "icon": "🔧",
            "name": tool_id,
        },
    )

    return f"{tool['icon']} {tool['name']}"


def format_arguments(tool_id, args):

    if tool_id == "get_weather":
        return f"City: {args.get('city', 'Unknown')}"

    if tool_id == "calculate":
        return f"Expression: {args.get('expression', '')}"

    if tool_id == "convert_currency":
        return (
            f"{args.get('amount', '')} "
            f"{args.get('from_currency', '')} → "
            f"{args.get('to_currency', '')}"
        )

    if tool_id == "text_utility":
        return (
            f"{args.get('operation', '')}: "
            f"{args.get('text', '')}"
        )

    return str(args)


# ============================================================
# AGENT ACTIVITY
# ============================================================

def render_activity(tool_calls):

    st.markdown("### 🎯 Agent Activity")

    st.caption(
        f"ToolMind selected {len(tool_calls)} tool"
        f"{'s' if len(tool_calls) != 1 else ''} to complete this task."
    )

    for index, call in enumerate(tool_calls, start=1):

        tool_id = call["tool"]

        with st.container(border=True):

            st.markdown(
                f"**{index:02d} · {tool_label(tool_id)}**"
            )

            st.caption(
                format_arguments(
                    tool_id,
                    call.get("arguments", {}),
                )
            )

            st.markdown("**Result**")

            st.code(
                str(call.get("result", "")),
                language="text",
            )

    if len(tool_calls) >= 2:

        st.markdown("---")

        st.markdown(
            """
            <div class="activity-step">
                🧠 <b>Analysis</b><br>
                <span style="opacity:0.65">
                Combining information returned by the selected tools.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="text-align:center; opacity:0.45;">
                ↓
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="activity-step">
                ✓ <b>Recommendation</b><br>
                <span style="opacity:0.65">
                Final answer generated from the tool results.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# RENDER ASSISTANT RESPONSE
# ============================================================

def render_assistant(
    reply,
    tool_calls,
):

    if reply.startswith("Error:"):

        st.error(reply)
        return

    if tool_calls:

        render_activity(tool_calls)

        st.markdown("---")

        st.markdown("### 🤖 ToolMind's Answer")

        st.markdown(reply)

    else:

        st.markdown(reply)


# ============================================================
# EXISTING CHAT HISTORY
# ============================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        if message["role"] == "user":

            st.markdown(message["content"])

        else:

            render_assistant(
                message["content"],
                message.get("tool_calls", []),
            )


# ============================================================
# CHAT INPUT
# ============================================================

user_input = st.chat_input(
    "Ask ToolMind to calculate, check weather, convert, analyze..."
)


# ============================================================
# HANDLE USER MESSAGE
# ============================================================

if user_input:

    # Store user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    # Agent response
    with st.chat_message("assistant"):

        with st.spinner("ToolMind is thinking..."):

            try:

                reply, tool_calls = ask_agent(
                    user_input,
                    st.session_state.history,
                )

            except Exception as exc:

                reply = (
                    "Something went wrong while processing "
                    "your request. Please try again."
                )

                tool_calls = []

        record_stats(tool_calls)

        render_assistant(
            reply,
            tool_calls,
        )

    # Store assistant message
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": reply,
            "tool_calls": tool_calls,
        }
    )