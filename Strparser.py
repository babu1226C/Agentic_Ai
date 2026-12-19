
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

load_dotenv(Path(__file__).with_name(".env"))

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.3
)

prompt = ChatPromptTemplate.from_template(
    "Answer the customer's question: {question}"
)

parser = StrOutputParser()

chain = prompt | llm | parser

response = chain.invoke({
    "question": "How can I return my order?"
})

print("\nCustomer Support Response:")
print(response)

