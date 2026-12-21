from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import dotenv
import requests
from langchain_core.tools import tool

dotenv.load_dotenv()

llm = ChatNVIDIA(
    model="nvidia/nemotron-3-ultra-550b-a55b",
    temperature=0,
)

message = []

# Tool Creation
@tool
def currency_converter(amount: float, from_currency: str, to_currency: str) -> float:
    """Get Exchange rate between two currencies."""

    url = f"https://api.frankfurter.dev/v2/rate/{from_currency.upper()}/{to_currency.upper()}"

    response = requests.get(url)
    data = response.json()
    rate =  data["rate"]

    converted_amount = amount * rate

    return converted_amount

llm_with_tool = llm.bind_tools([currency_converter])

# Tool Calling
message.append(HumanMessage(content="convert 1 dollar to rupee"))

llm_response = llm_with_tool.invoke(message)
message.append(llm_response)

# Tool Execution
tool_result = currency_converter.invoke(llm_response.tool_calls[0])
message.append(tool_result)

# final result
final_result = llm_with_tool.invoke(message)
print(final_result.content)