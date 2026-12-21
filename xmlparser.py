from langchain_core.output_parsers import XMLOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate

llm =  ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature=0.3    
)
parser = XMLOutputParser()
prompt = PromptTemplate(
   template = """
   Extract invoice details from {xml_response}
   {format_instructions}
""",
 input_variables=["topic"],
 partial_variables={
     "format_instructions" :
    parser.get_format_instructions()
  }
)

xml_response = """
<invoice>
  <invoice_number> INV101 </invoice_number>
  <customer_name> Rahul </customer_name>
  <total> 5000</total>
  <items>
     <item> KeyBoard</item>
     <item> Mouse </item>
  </items>
</invoice>

"""
chain = prompt|llm|parser #lcel chaining 

response =  chain.invoke({
    xml_response
})

print(response)

