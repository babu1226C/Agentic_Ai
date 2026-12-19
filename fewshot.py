from langchain_core.prompts import  FewShotPromptTemplate,PromptTemplate
#provides example to llm before asking it to perform
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

examples = [
    {"input": "Happy", "output": "positive"},
    {"input": "Terrible", "output": "negative"},
    {"input": "excellent", "output": "positive"}
]

example_prompt = PromptTemplate.from_template(
    "Input: {input}\nOutput:{output}"
)

prompt =  FewShotPromptTemplate(
    examples = examples,
    example_prompt = example_prompt,
    suffix = "Input: {input}\nOutput:",
    input_variables = ["input"]

)
print(prompt.format(input = "Amazing"))

llm =  ChatGroq(
    model = "openai/gpt-oss-120b"
)
formattted_prompt = prompt.format(input = "Amazing")
print(formattted_prompt)

response = llm.invoke(formattted_prompt)
print(response.content)