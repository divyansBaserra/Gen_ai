import os
os.environ['HF_HOME'] = 'D:/Huggingface_cache'

from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name = 'sentence-transformers/all-MiniLM-L6-v2')
text = 'what is the capital of uttarkhand?'
vector = embeddings.embed_query(text);
print(str(vector));



