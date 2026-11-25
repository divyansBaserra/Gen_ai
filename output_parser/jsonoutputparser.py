from langchain_google_genai import ChatGoogleGenerativeAI
# drawback -> schema structure is not their
from dotenv import load_dotenv
load_dotenv()

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')

parser = JsonOutputParser()

template1 = PromptTemplate(
    template='give me the name, age and city of {doctor_type} \n {format_instruction}', 
    input_variables=['doctor_type'],
    partial_variables={'format_instruction': parser.get_format_instructions() }
)
chain = template1 | model | parser 
result = chain.invoke({'doctor_type':'surgeon'})
print(result)
print(type(result))

# prompt = template1.format()

# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# print(final_result);


    
