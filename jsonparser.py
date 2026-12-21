from langchain_core.output_parsers import JsonOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate

llm =  ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature=0.3    
)
parser = JsonOutputParser()
prompt = PromptTemplate(
   template = """
   Recommend 3 laptops that are under 60,000 for programming
   Return product_name, price and purpose
   {format_instructions}
""",
 input_variables=[],
 partial_variables={
     "format_instructions" :
    parser.get_format_instructions()
  }
)

chain = prompt|llm|parser #lcel chaining 

response = chain.invoke({})

print(response)

{'laptops': 
 [{'product_name': 'Lenovo IdeaPad Slim 5 (AMD Ryzen 5 5625U, 8\u202fGB RAM, 512\u202fGB SSD, 15.6" FHD)', 'price': '₹58,990', 'purpose': 'General programming, web development, and light data‑science tasks – solid CPU performance with good battery life.'}, 
  {'product_name': 'HP Pavilion 15 (Intel Core i5‑1240P, 8\u202fGB RAM, 512\u202fGB SSD, 15.6" FHD)', 'price': '₹59,500', 'purpose': 'Full‑stack development and multitasking – balanced performance for IDEs, virtual machines, and occasional compilation.'},
    {'product_name': 'Acer Aspire 5 (AMD Ryzen 7 5700U, 8\u202fGB RAM, 1\u202fTB HDD + 256\u202fGB SSD, 15.6" FHD)', 'price': '₹57,750', 'purpose': 'Programming with large codebases and storage‑heavy projects – fast CPU plus hybrid storage for quick builds and ample space.'}]}

