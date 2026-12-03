from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import dotenv

dotenv.load_dotenv()

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest"
)

docs1 = Document (
    page_content="Virat kholi is one of the most successful batsmen in IPL history.",
    metadata={"Team": "Royal Challenges Banglore"}
)

docs2 = Document (
    page_content="Rohit Sharma is also the most successful batsmen in IPL history.",
    metadata={"Team": "Mumbai Indians"}
)

docs3 = Document (
    page_content="Jasprit Bumrah is one of the most successful Bowler in IPL history.",
    metadata={"Team": "Mumbai Indians"}
)

docs4 = Document (
    page_content="MS Dhoni is one of the most successful Captain in IPL history.",
    metadata={"Team": "Chennai Super Kings"}
)

docs = [docs1, docs2, docs3, docs4]

vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory='vector_Chroma.db',
    collection_name='sample'
)

ids = vector_store.add_documents(docs)
print(ids)

retriever = vector_store.as_retriever(search_kwargs={"k":5})
query = "how is successful batsmen."

result = retriever.invoke(query)

for i, doc in enumerate(result):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)