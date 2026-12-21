from langchain.tools import tool

@tool
def multiply(a:int , b: int) ->int:
    """this function multiplies two numbers"""
    return a*b

print(multiply.name)
print(multiply.description)
print(multiply.args)

result = multiply.invoke({
    "a":5, "b": 2
})

print(result)