from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest"
)

docs1 = Document (page_content="Langchain makes it easy to work with LLMs.")
docs2 = Document (page_content="Langchain is used to build LLM based application.")
docs3 = Document (page_content="Chroma is used to store and search document embeddings.")
docs4 = Document (page_content="Embeddings are vector representation of text.")
docs5 = Document (page_content="MMR helps you get diverse result when doing similarity search.")
docs6 = Document (page_content="Langchain supports chroma, FAISS, pinecorn, and more")

docs = [docs1, docs2, docs3, docs4, docs5, docs6]

vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory='MMR_Chroma.db',
    collection_name='sample'
)

retriver = vector_store.as_retriever(
    search_type = "mmr",
    search_kwargs={"k":4, "lambda_mult":1}
)

vector_store.add_documents(docs)

query = "What is Langchain ?"
result = retriver.invoke(query)

for i, doc in enumerate(result):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)