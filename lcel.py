
import asyncio

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq


# ==========================================
# 1. CREATE THE LCEL CHAIN
# ==========================================

prompt = ChatPromptTemplate.from_template(
    """
    You are a helpful customer support assistant.

    Answer the following customer question
    in 2-3 simple sentences.

    Question: {question}
    """
)



llm = ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature = 0

)
parser = StrOutputParser()

# LCEL PIPE OPERATOR
chain = prompt | llm | parser


# ==========================================
# 2. INVOKE()
# One input -> One complete output
# ==========================================

print("\n========== INVOKE ==========")

result = chain.invoke({
    "question": "What is machine learning?"
})

print(result)


# ==========================================
# 3. BATCH()
# Multiple inputs -> Multiple complete outputs
# ==========================================

print("\n========== BATCH ==========")

questions = [
    {"question": "What is Python?"},
    {"question": "What is LangChain?"},
    {"question": "What is artificial intelligence?"}
]

results = chain.batch(questions)

for index, answer in enumerate(results):
    print(f"\nQuestion {index + 1}: {questions[index]['question']}")
    print("Answer:", answer)


# ==========================================
# 4. STREAM()
# One input -> Output piece by piece
# ==========================================

print("\n========== STREAM ==========")

for chunk in chain.stream({
    "question": "Explain deep learning in simple words."
}):
    print(chunk, end=" ", flush=True)

print()


# ==========================================
# 5. AINVOKE()
# Async version of invoke()
# ==========================================

async def run_ainvoke():

    print("\n========== AINVOKE ==========")

    result = await chain.ainvoke({
        "question": "What is natural language processing?"
    })

    print(result)


# ==========================================
# 6. ABATCH()
# Async version of batch()
# ==========================================

async def run_abatch():

    print("\n========== ABATCH ==========")

    questions = [
        {"question": "What is a neural network?"},
        {"question": "What is deep learning?"},
        {"question": "What is generative AI?"}
    ]

    results = await chain.abatch(questions)

    for index, answer in enumerate(results):
        print(f"\nQuestion {index + 1}: {questions[index]['question']}")
        print("Answer:", answer)


# ==========================================
# 7. ASTREAM()
# Async version of stream()
# ==========================================

async def run_astream():

    print("\n========== ASTREAM ==========")

    async for chunk in chain.astream({
        "question": "Explain how ChatGPT works."
    }):
        print(chunk, end="", flush=True)

    print()


# ==========================================
# RUN ALL ASYNC METHODS
# ==========================================

async def main():

    await run_ainvoke()

    await run_abatch()

    await run_astream()


if __name__ == "__main__":

    # Run the synchronous methods first:
    # invoke(), batch(), stream()

    # Then run the asynchronous methods:
    # ainvoke(), abatch(), astream()

    asyncio.run(main())
