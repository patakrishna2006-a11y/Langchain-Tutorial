from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import dotenv
from langchain_core.tools import tool

dotenv.load_dotenv()

llm = ChatNVIDIA(
    model="nvidia/nemotron-3-ultra-550b-a55b",
    temperature=0,
)

message = []

# Step 1 - Tool Creation
@tool
def multiply(a:int, b:int) -> int:
    """ Give 2 number a and b, this tool return the product of those two number"""
    return a*b

# Step 2 - Tool Binding
llm_with_tool = llm.bind_tools([multiply])

# Step 3 - Tool Calling
message.append(
    HumanMessage(content="multiply 2 with 5")
)
result = llm_with_tool.invoke(message)  ## Human Message and AI Message both are store
message.append(result)

# Step 4 - Tool Execution
tool_result = multiply.invoke(result.tool_calls[0])
message.append(tool_result) ## Tool Message are store

print(message)
# Final Answer
final_result = llm_with_tool.invoke(message)
print(final_result.content)