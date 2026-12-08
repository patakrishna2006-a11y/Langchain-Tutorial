from langchain_core.tools import BaseTool
from pydantic import BaseModel,Field
from typing import Type

class MultiplyInput(BaseModel):
    a: int = Field(..., description="The first number to add")
    b: int = Field(..., description="The second number to add")

class MultiplyTool(BaseTool):
    name: str = "multiply"
    description: str = "Multiply two number"

    args_schema: Type[BaseTool] = MultiplyInput

    def _run(self, a: int, b: int) -> int:
        return a*b

multiply_tool = MultiplyTool()
result = multiply_tool.invoke({'a':3, 'b':4})
print(result)
print(multiply_tool.name)
print(multiply_tool.description)
print(multiply_tool.args)