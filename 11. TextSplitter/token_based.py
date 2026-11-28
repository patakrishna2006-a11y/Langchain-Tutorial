from langchain_text_splitters import TokenTextSplitter

markdown = """
# Python

Python is a popular programming language.

## Features

Python is easy to learn.
Python supports object-oriented programming.

## Applications

Python is used in AI and Machine Learning.

# Java

Java is an object-oriented programming language.

## Features

Java is platform independent.
Java supports multithreading.

##
Java is used for complex application building
"""

splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=20,
    chunk_overlap=5
)

chunks = splitter.split_text(markdown)
print(len(chunks))
for i in chunks:
    print("Chunks:",i,"\n")
