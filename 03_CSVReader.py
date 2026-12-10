from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path="Documents/students.csv")
docs = loader.load()

print(f"Loaded {len(docs)} rows")