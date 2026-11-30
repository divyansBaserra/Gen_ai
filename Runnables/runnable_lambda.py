from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
#used to make any python fnc into runnable  
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence,RunnableParallel,RunnablePassthrough,RunnableLambda

model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')


prompt1 = PromptTemplate(
    template='Write a short joke on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Explain this joke in 3-4 short lines: {joke}',
    input_variables=['topic']
)

parser = StrOutputParser()

seq_chian = RunnableSequence(prompt1,model,parser)

def count_word(sentence):
    return len(sentence.split())
# or (lambda x:len(x.split()))

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explain': RunnableSequence(prompt2,model,parser),
    'count': RunnableLambda(count_word),
})

final_chain = RunnableSequence(seq_chian,parallel_chain)
result = final_chain.invoke({'topic': 'Ai'})
# print(result)
final_result= """{} \n word count - {} \n explanation - {}""".format(result['joke'],result['count'],result['explain'])
print(final_result)
