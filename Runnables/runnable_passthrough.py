from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')

prompt1= PromptTemplate(
    template='Write a short 2-line joke on {topic}',
    input_variables={'topic'}
)

parser=StrOutputParser()
prompt2= PromptTemplate(
    template='Explain this joke in 1-2 simple sentences: {joke}',
    input_variables={'joke'}
)

seq_chain=RunnableSequence(prompt1,model,parser)

parallel_chain= RunnableParallel({
    'joke': RunnablePassthrough(),
    'explaination': RunnableSequence(prompt2,model,parser),
})

combine_chain = RunnableSequence(seq_chain,parallel_chain)
result = combine_chain.invoke({'topic':'AI'})
print(result)