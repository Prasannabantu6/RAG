from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

# Load PDF with page-level splitting
loader = PyPDFLoader("Documents/attention.pdf")
docs = loader.load()

# Configure the splitter
splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,          # Target chunk size
    chunk_overlap=100,       # Overlap between chunks
    length_function=len,     # How to measure size
    separators=["\n\n", "\n", " ", ""]
)

chunks = splitter.split_documents(docs)

print(f"Chunks: {len(chunks)}")
print(chunks[0].page_content[:150])