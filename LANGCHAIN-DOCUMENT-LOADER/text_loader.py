from langchain_community.document_loaders import TextLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')
parser = StrOutputParser()

loader = TextLoader('LANGCHAIN-DOCUMENT-LOADER/cricket.txt',encoding='utf-8') 
doc = loader.load() # list of documents

print(type(doc))
print(len(doc))
# print(doc[0] )
# print(doc[0].page_content)
# print(doc[0].metadata)

prompt = PromptTemplate(
    template = 'write a joke about {topic}',
    input_variables = {'topic'}, 
)
chain = prompt|model|parser
result = chain.invoke({'topic':doc[0].page_content})
print(result)
