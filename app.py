import streamlit as st

from langchain_core.messages import (
    AIMessage,
    HumanMessage
)

from agent import run_agent


# ============================================================
# Page Configuration
# ============================================================

st.set_page_config(
    page_title="Hybrid E-Commerce AI",
    page_icon="🛒",
    layout="centered"
)


# ============================================================
# Custom CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        padding-top: 2rem;
    }

    .app-header {
        text-align: center;
        padding: 1rem 0 2rem 0;
    }

    .app-title {
        font-size: 2.2rem;
        font-weight: 700;
        margin-bottom: 0.3rem;
    }

    .app-subtitle {
        font-size: 1rem;
        opacity: 0.7;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# Application Header
# ============================================================

st.markdown(
    '<div class="app-header">'
    '<div class="app-title">'
    '🛒 Hybrid E-Commerce AI'
    '</div>'
    '<div class="app-subtitle">'
    'Your AI-powered shopping assistant'
    '</div>'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# Sidebar
# ============================================================

with st.sidebar:

    st.title("🛒 AI Shopping Assistant")

    st.markdown(
        """
        ### What I can help with

        - 💰 Product prices
        - 📦 Stock availability
        - 🏷️ Discount requests
        - 🔄 Return policy
        - 🚚 Shipping information
        - 🕘 Store hours
        - 📋 Business policies
        """
    )

    st.divider()

    st.markdown("### Architecture")

    st.markdown(
        """
        **Groq LLM**

        ↓

        **LangGraph**

        ↓

        **Python Tools**

        ↓

        **SQLite + ChromaDB**
        """
    )

    st.divider()

    # --------------------------------------------------------
    # Clear Chat
    # --------------------------------------------------------

    if st.button(
        "🗑️ Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ============================================================
# Initialize Session State
# ============================================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# ============================================================
# Welcome Message
# ============================================================

if not st.session_state.messages:

    st.info(
        "👋 Hello! I'm your AI shopping assistant. "
        "Ask me about product prices, stock, discounts, "
        "shipping, returns, or store policies."
    )


# ============================================================
# Display Previous Messages
# ============================================================

for message in st.session_state.messages:

    if isinstance(
        message,
        HumanMessage
    ):

        with st.chat_message("user"):

            st.markdown(
                message.content
            )

    elif isinstance(
        message,
        AIMessage
    ):

        with st.chat_message("assistant"):

            st.markdown(
                message.content
            )


# ============================================================
# Chat Input
# ============================================================

user_input = st.chat_input(
    "Ask me about products, prices, discounts, or policies..."
)


# ============================================================
# Process New User Message
# ============================================================

if user_input:

    # --------------------------------------------------------
    # Display User Message
    # --------------------------------------------------------

    with st.chat_message("user"):

        st.markdown(
            user_input
        )

    # --------------------------------------------------------
    # Save User Message
    # --------------------------------------------------------

    st.session_state.messages.append(
        HumanMessage(
            content=user_input
        )
    )

    # --------------------------------------------------------
    # Generate AI Response
    # --------------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "Thinking..."
        ):

            try:

                # The latest HumanMessage is already added
                # to session state.
                #
                # We pass previous messages as history.
                #
                # run_agent() then adds user_input as the
                # latest message.

                previous_history = (
                    st.session_state.messages[:-1]
                )

                response = run_agent(
                    user_input=user_input,
                    chat_history=previous_history
                )

                # --------------------------------------------
                # Display Response
                # --------------------------------------------

                st.markdown(
                    response
                )

                # --------------------------------------------
                # Save AI Response
                # --------------------------------------------

                st.session_state.messages.append(
                    AIMessage(
                        content=response
                    )
                )

            except Exception as error:

                # --------------------------------------------
                # Development Error Display
                # --------------------------------------------

                st.error(
                    "The AI assistant encountered an error."
                )

                st.exception(
                    error
                )

                print(
                    "\nApplication Error:"
                )

                print(
                    error
                )