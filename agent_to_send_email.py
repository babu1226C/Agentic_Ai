r"""AI Essay Writing Agent: generate a 200-word essay on any topic, download it, or send it via email.

Run:  .\.venv\Scripts\python.exe -m streamlit run agent_to_send_email.py

.env (next to this file):
    GROQ_API_KEY=gsk_...
    SMTP_USER=you@gmail.com
    SMTP_PASSWORD=your-app-password
    # optional: SMTP_HOST=smtp.gmail.com  SMTP_PORT=587 (465 also works)  EMAIL_FROM=you@gmail.com
"""
import os
import re
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv(Path(__file__).with_name(".env"), override=True)
EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

essay_template = PromptTemplate.from_template(
    "Write a clear, well-structured essay on '{topic}' in exactly 200 words "
    "(including an introduction, body paragraphs, and a conclusion). "
    "Output ONLY the essay text, with no title, markdown headings, or extra commentary."
)


@dataclass
class Context:
    """Passed in from the frontend on each click. The model never sees or controls it."""
    recipient_email: str


@tool
def send_email(subject: str, body: str, runtime: ToolRuntime[Context]) -> str:
    """Send the essay email to the recipient entered in the app. Provide a short subject and the full plain-text body."""
    to = runtime.context.recipient_email
    if not EMAIL_RE.fullmatch(to or ""):
        return "Email NOT sent: the recipient email address is not valid."
    try:
        load_dotenv(Path(__file__).with_name(".env"), override=True)
        host, port = os.getenv("SMTP_HOST", "smtp.gmail.com"), int(os.getenv("SMTP_PORT", "587"))
        user, password = os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
        if not user or not password:
            raise RuntimeError("SMTP_USER / SMTP_PASSWORD are missing in the .env file.")
        msg = EmailMessage()
        msg["From"], msg["To"], msg["Subject"] = os.getenv("EMAIL_FROM", user), to, subject
        msg.set_content(body)
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=20) as s:
                s.login(user, password)
                s.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=20) as s:
                s.starttls()
                s.login(user, password)
                s.send_message(msg)
    except Exception as e:
        return f"Email NOT sent: {type(e).__name__}: {e}"
    return f"Email sent to {to}."


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.3,
    max_tokens=1500,
    reasoning_effort="low",
    max_retries=2,
)

email_agent = create_agent(
    model=llm,
    tools=[send_email],
    system_prompt=(
        "You send essays by email. Call send_email AT MOST ONCE with the given subject and the exact essay body "
        "provided by the user. Do NOT alter the essay text and do NOT retry send_email if it fails. "
        "The recipient's address is supplied by the app; never ask for it."
    ),
    context_schema=Context,
)

# ---------- frontend ----------
st.set_page_config(page_title="AI Essay Writing Agent", page_icon="📝")
st.title("📝 AI Essay Writing Agent")
st.write("Generate a 200-word essay on any topic and send it by email.")

topic = st.text_input("Enter Topic", value="AGENTIC AI")

if st.button("Generate Essay", type="primary"):
    if not topic.strip():
        st.error("Please enter a topic.")
        st.stop()
    with st.spinner("Generating essay..."):
        try:
            prompt = essay_template.format(topic=topic.strip())
            response = llm.invoke(prompt)
            generated = (response.content or "").strip()
            if not generated:
                st.error("The model returned an empty response. Please click Generate Essay again.")
                st.stop()
            st.session_state["essay_topic"] = topic.strip()
            st.session_state["essay_text"] = generated
        except Exception as e:
            st.error(f"Failed to generate essay: {e}")
            st.stop()

if "essay_text" in st.session_state and st.session_state["essay_text"]:
    current_topic = st.session_state.get("essay_topic", topic.strip())
    st.subheader(f"Essay on {current_topic}")
    essay_text = st.text_area("Generated Essay", key="essay_text", height=280)
    word_count = len(essay_text.split())
    st.markdown(f"**Word Count:** {word_count} / 200")

    safe_filename = re.sub(r"[^a-zA-Z0-9_-]+", "_", current_topic).strip("_") or "essay"
    st.download_button(
        label="Download Essay",
        data=essay_text,
        file_name=f"{safe_filename}_essay.txt",
        mime="text/plain",
    )

    st.divider()
    st.subheader("📧 Send Essay via Email")
    recipient_email = st.text_input("Recipient Email Address", placeholder="example@gmail.com")

    if st.button("Send Email"):
        if not EMAIL_RE.fullmatch(recipient_email.strip()):
            st.error("Enter a valid recipient email address.")
            st.stop()
        with st.spinner("Sending email..."):
            try:
                result = email_agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    f"Send this essay via email.\n"
                                    f"Subject: Essay on {current_topic}\n\n"
                                    f"Body:\n{essay_text}"
                                ),
                            }
                        ]
                    },
                    context=Context(recipient_email=recipient_email.strip()),
                )
            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.stop()

        tool_results = [m.content for m in result["messages"] if m.type == "tool"]
        status = tool_results[-1] if tool_results else "Email NOT sent: no result from the email tool."
        if status.startswith("Email sent"):
            st.success("Essay sent successfully!")
        else:
            st.error(status)
