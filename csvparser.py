from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate

llm =  ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature=0.3    
)
parser = CommaSeparatedListOutputParser()
prompt = PromptTemplate(
   template = """
   Generate 5 SEO keywords for {topic}
   {format_instructions}
""",
 input_variables=["topic"],
 partial_variables={
     "format_instructions" :
    parser.get_format_instructions()
  }
)

chain = prompt|llm|parser #lcel chaining 

response =  chain.invoke({
    "topic": "unicorn"
})

print(response)

