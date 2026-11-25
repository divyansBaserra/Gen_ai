from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()
embeddings = OpenAIEmbeddings(model='text-embedding-3-large',dimension=32)
result = embeddings.embed_query('what is the capital of delhi?')
print(str(result))