from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
load_dotenv()

model = ChatGoogleGenerativeAI(model = 'gemini-2.5-flash')

#prompt1 -> llm -> detailed output 
template1 = PromptTemplate(
    template= 'write a detailed report on {topic}',
    input_variables=['topic']
)
#prompt2 -> llm -> 5 line output
template2 = PromptTemplate(
    template = 'Write a 5 pointer summary on the following text. \n {text}',
    input_variables=['text']
)

parser = StrOutputParser()
chain = template1 | model | parser |template2 | model | parser
resultt=chain.invoke({'topic':'solar system'})
print(resultt)



