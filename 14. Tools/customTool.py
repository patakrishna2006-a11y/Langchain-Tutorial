from langchain_core.tools import tool

# Step 1 - Create a function
def multiply (a,b):
    """ Multiply two number """
    return a*b

# Step 2 - add type hints
def multiply (a: int, b: float) -> float:
    """ Multiply two number """
    return a*b

# Step 3 - add tool decorator
@tool
def multiply (a: int, b: float) -> float:
    """ Multiply two number """
    return a*b

result = multiply.invoke({"a":3, "b":4.5})
print(result)
print(multiply.name)
print(multiply.description)
print(multiply.args)
print(multiply.args_schema.model_json_schema())