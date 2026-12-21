
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_groq import ChatGroq

# =====================================
# STEP 1: CREATE TOOLS
# =====================================

employees = {
    "rahul": {
        "name": "Rahul",
        "salary": 50000,
        "experience": 3,
        "department": "IT"
    },
    "priya": {
        "name": "Priya",
        "salary": 70000,
        "experience": 5,
        "department": "HR"
    }
}


@tool
def get_employee(name: str) -> dict:
    """Get employee details using their name."""
    employee = employees.get(name.lower())

    if employee:
        return employee

    return {"error": "Employee not found"}


@tool
def calculate_bonus(name: str) -> str:
    """Calculate an employee's annual bonus.
    Rahul receives 10% of salary.
    Priya receives 15% of salary.
    """
    employee = employees.get(name.lower())

    if not employee:
        return "Employee not found"

    if name.lower() == "rahul":
        bonus = employee["salary"] * 0.10
    else:
        bonus = employee["salary"] * 0.15

    return f"{name}'s annual bonus is Rs. {bonus:.0f}"


@tool
def get_company_policy(topic: str) -> str:
    """Get company policy information about a topic."""
    policies = {
        "leave": "Employees receive 20 paid leaves per year.",
        "work from home": "Employees can work from home 2 days per week.",
        "working hours": "Working hours are 9 AM to 6 PM."
    }

    return policies.get(
        topic.lower(),
        "Policy information not available."
    )


# =====================================
# STEP 2: CREATE THE MODEL
# =====================================

llm = ChatGroq(
    model = "openai/gpt-oss-120b",
    temperature = 0

)


# =====================================
# STEP 3: CREATE THE AGENT
# =====================================

agent = create_agent(
    model=llm,
    tools=[
        get_employee,
        calculate_bonus,
        get_company_policy
    ],
    system_prompt="""
    You are an employee assistance agent.

    Use the available tools whenever employee
    information, bonus calculations, or company
    policies are needed.

    Do not invent employee details or policies.
    Explain the results clearly.
    """
)


# =====================================
# STEP 4: INVOKE THE AGENT
# =====================================

result = agent.invoke({
    "messages": [
        {
            "role": "user",
            "content": "What is Rahul's salary and annual bonus?"
        }
    ]
})


# =====================================
# STEP 5: PRINT FINAL ANSWER
# =====================================

print("\nFINAL ANSWER:")

print(result["messages"][-1].content)


# =====================================
# STEP 6: INSPECT ALL MESSAGES
# =====================================

print("\nCONVERSATION HISTORY:")

for message in result["messages"]:

    print("\nMessage type:", type(message).__name__)
    print("Content:", message.content)

    if getattr(message, "tool_calls", None):
        print("Tool calls:", message.tool_calls)
