from langchain_community.document_loaders import PyPDFLoader    # pip install pypdf

loader = PyPDFLoader("Documents/attention.pdf")

docs = loader.load()

print(f"Loaded {len(docs)} pages")

for i, doc in enumerate(docs):
    print(f"\nPage {i+1}:")
    print(doc.page_content)
    print(f"Metadata: {doc.metadata}")