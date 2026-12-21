from pydantic import BaseModel, Field 
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate
class Resume(BaseModel):

    name:str = Field(
        description= "Candidate name"
    )
    email:str = Field(
            description= "Candidate email"
        )
    experience:int = Field(
            description= "Candidate experience"
        )
    skillset: list[str] = Field(
                description= "Candidate skillset"
            )
    education: str = Field(
        description="Candidate Highest Education"
    )


parser = PydanticOutputParser(
    pydantic_object=Resume
)

llm =  ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature=0.3    
)

prompt = PromptTemplate(
    template = """
    Extract candidate details from this resume
    {resume}
    {format_instructions}
""",
   input_variables =["resume"],
   partial_variables={
       "format_instructions":
       parser.get_format_instructions()
   }
)

chain = prompt|llm|parser

response = chain.invoke({
    "resume" : """
    My name is Manogna 
    my email id is abc@example.com
    the skills i have are python, sql , machine learning.
    i have 2 years of experience
    i completed MCA
"""
})

print(response)
