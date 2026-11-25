from langchain_google_genai import ChatGoogleGenerativeAI 
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel,Field

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

# pydantic object i.e acting as schema
class Person(BaseModel):
    name: str = Field(description='Name of person')
    age: int = Field(gt=18,description='Age of person')
    city: str = Field(description='Name of the city the person belongs to ')

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template = 'Generate the name,age,city of a frictionl {place} person \n {format_instruction}',
    input_variables=['place'],
    partial_variables={'format_instruction': parser.get_format_instructions()}
)

chain = template | model | parser
result = chain.invoke({'place':'indian'})
print(result)