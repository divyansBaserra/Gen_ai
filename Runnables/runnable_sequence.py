from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()
from langchain_core.runnables import RunnableSequence

model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')

prompt1=PromptTemplate(
    template='write a joke about {topic}',
    input_variables={'topic'},
)

parser= StrOutputParser();

prompt2 = PromptTemplate(
    template='Explain the following joke - {topic}',

)

chain = RunnableSequence(prompt1 , model, parser, prompt2, model, parser)
print(chain.invoke({'topic':'AI'}))