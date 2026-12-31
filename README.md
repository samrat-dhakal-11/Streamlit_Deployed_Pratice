# Samrat AI

A clean, mobile-first AI chat application built solely with **Python**, **Streamlit**, **LangChain**, and **Groq** (`openai/gpt-oss-20b`).

## Features

- **Streaming replies** powered by `ChatGroq` and `st.write_stream`, with a typing indicator until the first chunk arrives.
- **Rolling conversation memory** that summarizes older turns past 12 messages (while keeping the latest 4 verbatim) and hides the system prompt and summary from the UI.
- **Multiple chats per session** with New chat, sidebar search, active conversation highlight, and Regenerate on the last reply.
- **Privacy by default**: conversations stay strictly in each visitor's `st.session_state` so public users never see each other's chats. Optional local JSON persistence is enabled only with `PERSIST_HISTORY=true`.
- **Themeable brand UI**: original SVG spark logo, magenta (`#B5179E`) and violet (`#7209B7`) palette, Inter typography, light and dark themes meeting WCAG AA contrast, designed for 360px–390px phones and a ~760px desktop chat column.
- **Built-in controls**: optional user name, typing `end` for a friendly sign-off (with Resume), confirmation dialog to clear a conversation, and Markdown transcript export.
- **Safe error handling**: friendly API/rate-limit notices with a Retry button; keys and stack traces are never shown or logged.

## Screenshots

> Add screenshots here after running the app locally at phone width (`390×844`) and desktop width (`1280×800`) in both light and dark themes.

## Folder Structure

```text
Streamlit_Deployed_Pratice/
├── simple_chatbot_in_langchain.py  # Entry point (calls main() only)
├── samrat_ai/
│   ├── __init__.py
│   ├── app.py                      # Page config, caching, session wiring
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py             # Constants, paths, secrets lookup
│   ├── core/
│   │   ├── __init__.py
│   │   ├── llm.py                  # Groq client, streaming, safe errors
│   │   ├── memory.py               # Rolling summarization
│   │   └── prompts.py              # System, summary, and sign-off prompts
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── repository.py           # Atomic JSON load/save/search/delete
│   │   └── export.py               # Markdown transcript export
│   └── ui/
│       ├── __init__.py
│       ├── theme.py                # Injects CSS and active theme tokens
│       ├── header.py               # Slim single-row header
│       ├── sidebar.py              # New chat, search, recent chats, settings
│       ├── chat.py                 # Messages, streaming, regenerate, retry
│       ├── empty_state.py          # Glowing logo, greeting, suggestions
│       └── dialogs.py              # Clear confirmation dialog
├── assets/
│   ├── logo.svg                    # Original spark logo
│   └── styles.css                  # Layout and brand styling
├── data/
│   └── .gitkeep                    # Local JSON chats (gitignored)
├── tests/
│   ├── test_repository.py
│   ├── test_memory.py
│   └── test_export.py
├── .streamlit/
│   ├── config.toml                 # Client settings and light/dark themes
│   └── secrets.toml.example        # Template for secrets.toml
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Local Setup

1. Activate your Python virtual environment (or create one, e.g. `.venv`):

   ```bash
   source .streamlit/bin/activate   # or .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt -r requirements-dev.txt
   ```

3. Configure your Groq API key using **either** `.env` or `.streamlit/secrets.toml`:

   ```bash
   cp .env.example .env
   # Edit .env and set GROQ_API_KEY=your_key
   ```

   *(Optional for single-user local persistence)*: set `PERSIST_HISTORY=true` in your environment to save conversations atomically to `data/conversations.json`. Leave it `false` for public deployments.

4. Run the app:

   ```bash
   streamlit run simple_chatbot_in_langchain.py
   ```

## Running Tests

Tests run completely offline using a fake model and temporary directories:

```bash
pytest -v
```

## Streamlit Community Cloud Secrets

1. Open your app dashboard at [share.streamlit.io](https://share.streamlit.io/).
2. Select **Samrat AI** (`samratdhakal.streamlit.app`) → **Settings** → **Secrets**.
3. Paste:

   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```

4. Click **Save** and reboot the app if needed. Do **not** set `PERSIST_HISTORY=true` on Community Cloud.

## Merging, Checking Live App, and Rolling Back

1. Push the refactor branch for review (does **not** update the live app):

   ```bash
   git push -u origin refactor/samrat-ai
   ```

2. When ready to deploy to the live app, merge into `main` and push:

   ```bash
   git checkout main
   git merge --no-ff refactor/samrat-ai
   git push origin main
   ```

3. Verify `https://samratdhakal.streamlit.app/`:
   - Empty state loads with the spark logo and 4 suggestions.
   - Replies stream and **Regenerate** works.
   - Sidebar opens/closes on mobile, search filters chats, **Clear** asks for confirmation, and **Download as Markdown** works.
   - Open two different browsers (or an incognito window) and confirm chats are isolated.

4. **Rollback** if anything goes wrong:

   ```bash
   git checkout main
   git revert -m 1 HEAD
   git push origin main
   ```
   Community Cloud automatically redeploys the previous working state.
