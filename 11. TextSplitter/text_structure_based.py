from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(r"C:\Users\patak\OneDrive\Desktop\Langchain\10. Document loader\LangChain Notes.pdf")

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000,
    chunk_overlap = 0,
    separators=[
        "\n\n", "\n", "_", ""
    ]
)

chunks = splitter.split_documents(docs)

print(len(chunks))
print(chunks[0].page_content, chunks[1].page_content)