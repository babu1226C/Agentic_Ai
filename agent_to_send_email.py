"""Customer support responder: fill the form, click "Send Email", and the agent writes the reply and emails it.

Run:  streamlit run customer_support_responder.py

.env (next to this file):
    GROQ_API_KEY=gsk_...
    SMTP_USER=you@gmail.com            # the account that SENDS the mail
    SMTP_PASSWORD=your-app-password    # Gmail: create an "App password" (your normal password won't work)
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
from langchain.agents import create_agent                      # <- create_agent
from langchain.tools import ToolRuntime, tool
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv(Path(__file__).with_name(".env"), override=True)
EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")

# ---------- prompt (same as before; only the missing spaces between the lines were added) ----------
template = PromptTemplate.from_template(
    "write a polite, empathetic response to {customer_name} regarding their issue with {product}. "
    "Their complaint is {complaint}. "
    "offer a {resolution} and keep the tone {tone}. "
    "while generating response add our company details as abc.pvtltd and email as abc@example.com"
)

# ---------- the email tool ----------
@dataclass
class Context:
    """Passed in from the frontend on each click. The model never sees or controls it."""
    recipient_email: str


@tool
def send_email(subject: str, body: str, runtime: ToolRuntime[Context]) -> str:
    """Send the email to the customer at the address entered in the app. Provide a short subject and the full plain-text body."""
    to = runtime.context.recipient_email                    
       # comes from the text box, NOT from the model
    if not EMAIL_RE.fullmatch(to or ""):
        return "Email NOT sent: the customer email address is not valid."
    try:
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
                s.starttls() #this method helps us to start titles
                s.login(user, password)
                s.send_message(msg)
    except Exception as e:                                     # report what really happened
        return f"Email NOT sent: {type(e).__name__}: {e}"
    return f"Email sent to {to}."


llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0.2,
    max_retries=2,
)

agent = create_agent(
    model=llm,
    tools=[send_email],
    system_prompt=(
        "You are a customer support agent for abc.pvtltd. You will receive instructions for a reply to a customer. "
        "Write the email exactly as instructed, then call send_email AT MOST ONCE with a short subject and the "
        "full plain-text body. Do NOT retry send_email if it fails. The customer's address is supplied by the app; never ask for it. "
        "After the tool returns, say in one sentence whether the email was sent."
    ),
    context_schema=Context,
)

# ---------- frontend ----------
st.title("Customer support responder")
customer_name = st.text_input("customer_name", value="priya")
customer_email = st.text_input("customer_email", value="priya@example.com")
product = st.text_input("product", value="earbuds")
complaint = st.text_input("complaint", value="left earbud is not working")
resolution = st.text_input("resolution", value="need replacement")
tone = st.text_input("tone", value="reassurance")

if st.button("Send Email"):
    if not EMAIL_RE.fullmatch(customer_email.strip()):
        st.error("Enter a valid customer email address.")
        st.stop()
    prompt = template.format(customer_name=customer_name, product=product,
                             complaint=complaint, resolution=resolution, tone=tone)
    with st.spinner("Writing and sending..."):
        try:
            result = agent.invoke({"messages": [{"role": "user", "content": prompt}]},
                                  context=Context(recipient_email=customer_email.strip()))
        except Exception as e:                                 # e.g. missing GROQ_API_KEY
            st.error(f"Something went wrong: {e}")
            st.stop()

    # what the agent actually did: the email it wrote + what the tool returned
    sent_calls = [c for m in result["messages"] if m.type == "ai" for c in m.tool_calls if c["name"] == "send_email"]
    tool_results = [m.content for m in result["messages"] if m.type == "tool"]
    if not sent_calls:
        st.warning("The agent did not send an email.")
        st.write(result["messages"][-1].content)
    else:
        status = tool_results[-1] if tool_results else "Email NOT sent: no result from the email tool."
        (st.success if status.startswith("Email sent") else st.error)(status)
        st.subheader(sent_calls[-1]["args"].get("subject", ""))
        st.text(sent_calls[-1]["args"].get("body", ""))
