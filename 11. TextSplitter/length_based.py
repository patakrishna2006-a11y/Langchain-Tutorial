from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(r"C:\Users\patak\OneDrive\Desktop\Langchain\10. Document loader\LangChain Notes.pdf")

docs = loader.load()

splitter = CharacterTextSplitter(
    chunk_size = 10000,
    chunk_overlap = 1000,
    separator=''
)

result = splitter.split_documents(docs)
print(result[0].page_content, result[1].page_content, result[2].page_content)   