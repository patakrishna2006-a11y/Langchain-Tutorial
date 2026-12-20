from langchain_core.tools import tool

# Custom tools
@tool
def add(a, b):
    """ Add two number """
    return a+b

@tool
def subtract(a, b):
    """ Substract two number """
    return a-b

@tool
def multiply(a, b):
    """ Multiply two number """
    return a*b 

@tool
def divide(a, b):
    """ Divide two number """
    if b == 0:
        print("The second number should not be zero.")
    else:
        return a/b

class MathToolKit:
    def get_tools(self):
        return [add, subtract, multiply, divide]

math_tool = MathToolKit()

tools = math_tool.get_tools()

print(add.invoke({"a": 3.5, "b": -5.7}))
print(subtract.invoke({"a": -10, "b": 5}))
print(multiply.invoke({"a": -3, "b": -5}))
print(divide.invoke({"a": 10, "b": 2}))