#message_holder + llm calling + chain + dynamic variables :
from langchain_core.prompts import ChatPromptTemplate,PromptTemplate,MessagesPlaceholder
from langchain_core.messages import AIMessage,HumanMessage
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","you are a helpuful concise assistant"),
        MessagesPlaceholder(variable_name="history"),
        ("human","{input}")
    ]
    
) 

llm  = ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature = 0

)

history =[]

chain = prompt|llm

#turn 1 

user_mesg_1 = "hi i am manogna and i love hiking"
res_1 = chain.invoke(
    {
        "history": history,
        "input": user_mesg_1
    }
)

print(res_1.content)

history.append(HumanMessage(content= user_mesg_1))
history.append(AIMessage(res_1.content))
#turn 2
user_mesg_2 = "what is my name and what are my hobbies "
res_2 = chain.invoke(
    {
        "history": history,
        "input": user_mesg_2
    }
)

history.append(HumanMessage(content= user_mesg_1))
history.append(AIMessage(res_1.content))

print(res_2.content)