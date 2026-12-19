from langchain_core.prompts import PromptTemplate
import streamlit as st
from langchain_groq import ChatGroq

template = PromptTemplate.from_template(
  "write a polite, empathatic response to {customer_name} regarding their issue with {product} Their complaint is {complaint}"  
  "offer a {resolution} and keep the tone {tone}"

)
llm = ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature= 0.2
)

chain = template|llm

st.title("Customer support responder")
customer_name = st.text_input("customer_name",value="priya")
product = st.text_input("product",value = "earbuds")
complaint = st.text_input("complaint",value = "left earbud is not working")
resolution = st.text_input("resolution",value = "need replacement")
tone = st.text_input("tone",value = "reassurance")

if st.button("Generate Response"):
    response = chain.invoke(
        {"customer_name" : customer_name,
       "product":product,
        "complaint":complaint,
        "resolution":resolution,
        "tone":tone
        }
    )
    st.write(response.content)