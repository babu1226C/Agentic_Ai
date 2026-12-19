from langchain_core.prompts import PromptTemplate
import streamlit as st
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

template = PromptTemplate.from_template(
    """
Write a polite, empathetic response to {customer_name}
regarding their issue with {product}.

Their complaint is: {complaint}
Offer a resolution: {resolution}
Keep the tone: {tone}

Follow these instructions:
1. Greet the customer by name.
2. Apologize for the inconvenience.
3. Explain the proposed resolution clearly.
4. Keep the response professional and reassuring.
5. Do not include HTML tags.
6. Do not invent contact details or promise an approved replacement.

End the response exactly like this:

Warm regards,
{your_name}
Customer Support Team
{company_name}
"""
)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

chain = template | llm

st.title("Customer Support Responder")

customer_name = st.text_input("Customer Name", value="Priya")
product = st.text_input("Product", value="Earbuds")
complaint = st.text_input(
    "Complaint",
    value="Left earbud is not working"
)
resolution = st.text_input(
    "Resolution",
    value="Need replacement"
)
tone = st.text_input("Tone", value="Reassuring")

# NEW INPUT FIELDS
your_name = st.text_input("Your Name")
company_name = st.text_input("Company Name")

if st.button("Generate Response"):

    if not your_name.strip() or not company_name.strip():
        st.warning("Please enter your name and company name.")
    else:
        response = chain.invoke({
            "customer_name": customer_name,
            "product": product,
            "complaint": complaint,
            "resolution": resolution,
            "tone": tone,
            "your_name": your_name,
            "company_name": company_name
        })

        st.subheader("Generated Response")
        st.write(response.content)