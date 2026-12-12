from langchain_community.tools import RequestsGetTool
from langchain_community.utilities.requests import RequestsWrapper
import json

# Create the HTTP request wrapper
requests_wrapper = RequestsWrapper()

# Initialize the GET tool
get_tool = RequestsGetTool(
    requests_wrapper=requests_wrapper,
    allow_dangerous_requests=True
)

# Send GET request
url = "https://api.github.com/users/patakrishna2006-a11y"
result = get_tool.invoke(url)

# Parse JSON response
data = json.loads(result)

print("Username:", data.get("login"))
print("Name:", data.get("name"))
print("Location:", data.get("location"))
print("Public Repositories:", data.get("public_repos"))
print("Followers:", data.get("followers"))