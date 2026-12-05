from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader('LANGCHAIN-DOCUMENT-LOADER/dl-curriculum.pdf')
doc=loader.load()

splitter = CharacterTextSplitter(
    chunk_size=255,
    chunk_overlap=0,
    separator=''
)
result = splitter.split_documents(doc)

print('\n')
print(result[55].page_content) #dcoument object hoga yeh sab 
print('\n')
print(result[56].page_content)
print('\n')
print(result[57].page_content)
