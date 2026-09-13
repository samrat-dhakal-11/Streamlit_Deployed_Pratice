import os
import streamlit as st
import json
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import SystemMessage
from dotenv import load_dotenv

# Page configuration
st.set_page_config(
    page_title="LangChain Groq Chatbot", page_icon="🤖", layout="centered"
)

env_path = Path(__file__).resolve().parent.parent / ".env"
Filename = "chat_session.json"

load_dotenv(dotenv_path=env_path)
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
  st.error(
      "GROQ_API_KEY not found! Please check your .env file location or"
      " configuration."
  )
  st.stop()

# Initialize Groq Model
modell = ChatGroq(model="openai/gpt-oss-20b", api_key=api_key)


def load_chat_history():
  if os.path.exists(Filename):
    with open(Filename, "r", encoding="utf-8") as file:
      try:
        return json.load(file)
      except json.JSONDecodeError:
        return []
  else:
    initial_data = [{
        "role": "system",
        "content": "Chat session initialized successfully.",
    }]
    with open(Filename, "w", encoding="utf-8") as file:
      json.dump(initial_data, file, indent=4, ensure_ascii=False)
    return initial_data


def save_chat_history(chat_history):
  with open(Filename, "w", encoding="utf-8") as file:
    json.dump(chat_history, file, indent=4, ensure_ascii=False)


def summarize_old_chat_history(chat_history):
  summary_prompt = PromptTemplate(
      input_variables=["chat_history"],
      template=(
          "Summarize the following chat history concisely, retaining key"
          " context:\n{chat_history}\nSummary:"
      ),
  )
  summary_input = summary_prompt.format(chat_history=json.dumps(chat_history))
  summary_response = modell.invoke([SystemMessage(content=summary_input)])
  summary_text = summary_response.content
  return [{
      "role": "system",
      "content": f"Summary of previous chat: {summary_text}",
  }]


# Initialize session state for chat history
if "chat_history" not in st.session_state:
  st.session_state.chat_history = load_chat_history()

st.title("💬 LangChain Groq Chatbot")
st.caption(
    "🚀 Powered by LangChain, Groq, and Local JSON Memory Management (UTF-8)"
)

# Sidebar for user profile/actions
with st.sidebar:
  st.header("Session Settings")
  user_name = st.text_input("Enter your Name:", value="User")

  if st.button("🗑️ Clear Chat History"):
    if os.path.exists(Filename):
      os.remove(Filename)
    st.session_state.chat_history = load_chat_history()
    st.rerun()

# Ensure base system introduction exists for the user
if len(st.session_state.chat_history) <= 1:
  st.session_state.chat_history.append({
      "role": "system",
      "content": (
          f"Hello {user_name}, You are a user of this Chat Model, You can ask"
          " me any question and I will try to answer it as best as I can."
      ),
  })
  save_chat_history(st.session_state.chat_history)

# Display prior chat messages (ignoring pure raw system prompts if preferred, or keeping them visible)
for message in st.session_state.chat_history:
  role = message.get("role")
  content = message.get("content")

  if role == "user":
    with st.chat_message("user"):
      st.markdown(content)
  elif role == "assistant":
    with st.chat_message("assistant"):
      st.markdown(content)
  elif role == "system" and "Summary" in content:
    with st.chat_message("ai", avatar="🧠"):
      st.info(content)

# Handle user input via Streamlit chat widget
user_query = st.chat_input(f"Ask me a question dear {user_name}...")

if user_query:
  if user_query.lower() == "end":
    st.success("Chat session has ended.")
    st.session_state.chat_history.append({
        "role": "system",
        "content": f"User {user_name} has ended the chat session.",
    })
    save_chat_history(st.session_state.chat_history)
  else:
    # Append user query
    st.session_state.chat_history.append({"role": "user", "content": user_query})

    # Sliding Window + Summarization Logic
    if len(st.session_state.chat_history) > 8:
      recent_messages = st.session_state.chat_history[-3:]
      old_messages = st.session_state.chat_history[:-3]
      with st.spinner("Summarizing old chat memory..."):
        compressed_summary = summarize_old_chat_history(old_messages)
        st.session_state.chat_history = compressed_summary + recent_messages

    # Generate model response
    try:
      with st.spinner("Generating response..."):
        assistant_res = modell.invoke(st.session_state.chat_history)
        assistant_response = assistant_res.content
    except Exception as e:
      assistant_response = f"Error generating response: {e}"

    # Append assistant response
    st.session_state.chat_history.append(
        {"role": "assistant", "content": assistant_response}
    )
    save_chat_history(st.session_state.chat_history)

    # Rerun to update UI dynamically
    st.rerun()

# streamlit run simple_chatbot_in_langchain.py
