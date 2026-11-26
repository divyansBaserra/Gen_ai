from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()

model = ChatGoogleGenerativeAI(model = 'gemini-2.5-flash')

#prompt1 -> llm -> detailed output 
template1 = PromptTemplate(
    template= 'write a detailed report on {topic}',
    input_variables=['topic']
)
#prompt2 -> detailed output -> 5 line output
template2 = PromptTemplate(
    template = 'Write a 5 line summary on the following text. \n {text}',
    input_variables=['text']
)

prompt1 = template1.invoke({
    'topic': 'black hole',
}) 
 
result = model.invoke(prompt1)

prompt2 = template2.invoke({
    'text': result.content,
})  

result1 = model.invoke(prompt2)

print(result1.content)




