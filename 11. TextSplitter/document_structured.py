from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_community.document_loaders import PythonLoader

loader = PythonLoader(r"C:\Users\patak\OneDrive\Desktop\Langchain\9. Runnables\runnable_branch.py")

docs = loader.load()

splitter = RecursiveCharacterTextSplitter.from_language(
    language = Language.PYTHON,
    chunk_size = 200,
    chunk_overlap = 20,
)

chunks = splitter.split_documents(docs)
print(len(chunks))
print(chunks[0].page_content, chunks[1].page_content)