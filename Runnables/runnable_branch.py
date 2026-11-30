from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
# LCEL - LangChain Expression Language
# as RunnableSequence is used the most,the creators of langchain thought of a much easier way to use RunnableSequence
# so instead of chain = RunnableSequence(prompt, model, parser) --> chain = prompt | model | parser
# so we are using pipe (|) operator
# it is a declarative way of defining a chain
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableSequence,RunnablePassthrough,RunnableBranch

model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')
parser = StrOutputParser()

prompt1 = PromptTemplate(
    template ='Write a detailed report on {topic}',
    input_variables = ['topic']
)

prompt2= PromptTemplate(
    template='shortly summarize this {text}',
    input_variables=['text']
)

report_gen_chain = RunnableSequence(prompt1,model,parser)
branch_chain = RunnableBranch(
    (lambda x:len(x.split())>500,RunnableSequence(prompt2,model,parser)),
    RunnablePassthrough(),
)

final_chain=RunnableSequence(report_gen_chain,branch_chain)
result=final_chain.invoke({'topic':'Russia vs Ukraine'})
print(result)

# final_chain = RunnableSequence(
#     report_gen_chain,
#     {"report": RunnablePassthrough(), "summary": branch_chain},
# )

# result = final_chain.invoke({"topic": "Russia vs Ukraine"})
# final_result = """{} \n \n summary - {}""".format(
#     result["report"],
#     result["summary"]
# )

# print(final_result)

final_chain.get_graph().print_ascii()


