from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
# drawback -> data validation   
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import ResponseSchema, StructuredOutputParser

model = ChatGoogleGenerativeAI(
    model='gemini-3.5-flash-lite', 
    response_mime_type='application/json'
)

schema = [
    ResponseSchema(name = 'fact_1', description ='Content about fact 1 ' ),
    ResponseSchema(name = 'fact_2', description ='Content about fact 2 '),
    ResponseSchema(name = 'fact_3', description ='Content about fact 3 '),
]

parser = StructuredOutputParser.from_response_schemas(schema)

template= PromptTemplate(
    template='give me 3 line summary {topic} \n {format_instruction}',
    input_variables=['topic'],
    partial_variables={'format_instruction':parser.get_format_instructions()}
)


chain = template | model | parser
result = chain.invoke({'topic':'earth'})
print(result)


# prompt = template.invoke({
#     'topic':'earth',
# })
# result = model.invoke(prompt)
# final_result = parser.parse(result.content)
# print(final_result)
