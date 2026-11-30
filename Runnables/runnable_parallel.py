from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from langchain_core.runnables import RunnableSequence

model = ChatGoogleGenerativeAI(model ='gemini-3.5-flash-lite')

prompt1=PromptTemplate(
    template='Write a tweet for twitter on {topic}',
    input_variables={'topic'}
)
prompt2=PromptTemplate(
    template='Write a post for linkedin on {topic}',
    input_variables={'topic'}
)

parser = StrOutputParser()

parallel_chain= RunnableParallel({
    'twitter':RunnableSequence(prompt1,model,parser),
    'linkedin':RunnableSequence(prompt2,model,parser),
})

result = parallel_chain.invoke({'topic':'Ai'})
print(result['twitter'])
print(result['linkedin'])

