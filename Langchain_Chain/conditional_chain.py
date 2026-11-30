from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableBranch,RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel ,Field
from typing import Literal

model=ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
parser = StrOutputParser()

class Feedback(BaseModel):
    sentiment : Literal['positive','negative'] = Field(description='Give me the feedback of sentiment')


parser2 = PydanticOutputParser(pydantic_object=Feedback)
template= PromptTemplate(
    template='Classify the sentiment of the following feedback text into positive or negitive \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)
classifier_chain = template | model | parser2

template1=PromptTemplate(
    template='Write an appropriater response to this positive feedback \n{feedback}',
    input_variables=['feedback'],

)
template2=PromptTemplate(
    template='Write an appropriater response to thsi negative feedback \n{feedback}',
    input_variables=['feedback'],

)

branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive',template1 | model | parser),
    (lambda x:x.sentiment == 'negative',template2 | model | parser),
    # converting it into a runnable using RunnableLamnda and it covert lambda function into fct 
    RunnableLambda(lambda x:'could not find sentiment')
    
)

chain =classifier_chain | branch_chain
result = chain.invoke({"feedback":'This is a beautiful phone'})
# classifier_chain.get_graph().print_ascii()
print(result)
chain.get_graph().print_ascii()

