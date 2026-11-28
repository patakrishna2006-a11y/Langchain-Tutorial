from langchain_text_splitters import MarkdownHeaderTextSplitter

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

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]
)

chunks = splitter.split_text(markdown)
print(len(chunks))
for i in chunks:
    print(i.page_content, "\n") 
    print(i.metadata)
