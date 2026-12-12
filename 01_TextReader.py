from langchain_community.document_loaders import TextLoader # pip install langchain-community

loader = TextLoader("Documents/speech.txt", encoding="utf-8")
docs = loader.load()

# Each doc contains text + metadata
print(f"Loaded {len(docs)} documents")

print(docs[0].page_content)
print(docs[0].metadata)python