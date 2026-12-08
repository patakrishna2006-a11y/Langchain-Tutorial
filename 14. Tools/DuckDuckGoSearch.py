# Method 1
from langchain_community.tools import DuckDuckGoSearchResults

search_tool1 = DuckDuckGoSearchResults(
    output_format="list"
)

result1 = search_tool1.invoke("what is Human brain")

print(result1)

# Method 2

from langchain_community.tools import DuckDuckGoSearchRun

search_tool = DuckDuckGoSearchRun()

result = search_tool.invoke("what is Human brain")
print("===== Result =====")
print(result)