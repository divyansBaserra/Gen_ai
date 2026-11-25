from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
# simple chain
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

template = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)

model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')

parser = StrOutputParser() 

chain = template | model | parser 
# this way of | is called langchain expression language
result = chain.invoke({'topic':'surgeon'})

print(result);

chain.get_graph().print_ascii()






