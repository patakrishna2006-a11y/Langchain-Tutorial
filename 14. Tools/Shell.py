from langchain_community.tools import ShellTool

shell_tool = ShellTool()

result = shell_tool.invoke('ls')
result1 = shell_tool.invoke('whoami')
result2 = shell_tool.invoke('python --version')
result3 = shell_tool.invoke('ollama --version')
result4 = shell_tool.invoke('systeminfo')
result5 = shell_tool.invoke('dir')
result6 = shell_tool.invoke('ipconfig')
print(result, result1, result2, result3, result4, result5, result6)