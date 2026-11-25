from langchain_huggingface import OpenAIEmbeddings
from dotenv import load_dotenv
# multi query embedding
load_dotenv()
documents = [
    'Delhi is the capital of india',
    'Kolkata is the capital of west bengal',
    'Paris is the capital of france',
]
embeddings = OpenAIEmbeddings(model='text-embedding-3-large',dimension=32)
result = embeddings.embed_documents(documents)
print(str(result))