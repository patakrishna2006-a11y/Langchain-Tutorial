from langchain_experimental.text_splitter import SemanticChunker
from langchain_ollama import OllamaEmbeddings
import dotenv

dotenv.load_dotenv()

embeddings = OllamaEmbeddings(
    model="nomic-embed-text:latest"
)


splitter = SemanticChunker(
    embeddings=embeddings,
    breakpoint_threshold_type="standard_deviation",
    breakpoint_threshold_amount=1
)

text = """
Farmers were working hard in the fields, preparing the soil
and planting seeds for the next season.

The Indian Premier League (IPL) is the biggest cricket league
in the world. People watch matches and cheer for their teams.

Terrorism is a big danger to peace and safety. It causes harm
to people and creates fear in cities and villages.
"""

chunks = splitter.split_text(text)
print(len(chunks))
print(chunks[0], "\n")
print(chunks[1])
