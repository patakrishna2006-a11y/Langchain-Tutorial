from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import dotenv

dotenv.load_dotenv()

embeddings = OllamaEmbeddings(
    model="embeddinggemma-2:latest"
)

docs1 = Document (
    page_content="Virat kholi is one of the most successful batsmen in IPL history.",
    metadata={"Team": "Royal Challenges Banglore"}
)

docs2 = Document (
    page_content="Rohit Sharma is also the most successful batsmen in IPL history and known as Hitman.",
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
    persist_directory='Chroma2.db',
    collection_name='sample'
)

ids = vector_store.add_documents(docs)
print(ids, '\n')

# view data
print("------------ view data -----------------")
result = vector_store.get(include=['embeddings','documents','metadatas'])
print(result,"\n")

# search data
print("------------ search data -----------------")
answer = vector_store.similarity_search_with_score(
    query='who among these are a batsman',
    k=2
)

print(answer, "\n")

# update the data
print("------------ update data -----------------")
docs5 = Document (
    page_content="Virat kholi is one of the most successful batsmen in IPL history. He is 50 years old.",
    metadata={"Team": "Royal Challenges Banglore"}
)
vector_store.update_document(document_id='f9472f29-1e79-4ee2-891b-882122f2c26e', document=docs5)
result = vector_store.get(include=['embeddings','documents','metadatas'])
print(result, "\n")

# delete data
print("------------ delete data -----------------")
vector_store.delete(ids='f9472f29-1e79-4ee2-891b-882122f2c26e')
result = vector_store.get(include=['embeddings','documents','metadatas'])
print(result)