from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel

model = ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
template = PromptTemplate(
    # notes
   template ='Generate a short notes on {topic}',
   input_variables=['topic'],

)

model1= ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
template1 = PromptTemplate(
    # quiz
    template='Generate a short 5 quiz with ans on {text}',
    input_variables=['text']
)

# note+quiz
model2=ChatGoogleGenerativeAI(model='gemini-3.5-flash-lite')
template2= PromptTemplate(
    template='Combine both notes and quiz with ans and display \n {notes} and {quiz}',
    input_variables=['notes','quiz']
)

parser = StrOutputParser()
parllel_chain = RunnableParallel({
    'notes': template | model | parser,
    'quiz': template1 |model1 | parser,
}
)

merge_chain = template2 | model2 | parser

chain = parllel_chain | merge_chain

text = """
Support vector machines (SVMs) are a set of supervised learning methods used for classification, regression and outliers detection.

The advantages of support vector machines are:

Effective in high dimensional spaces.

Still effective in cases where number of dimensions is greater than the number of samples.

Uses a subset of training points in the decision function (called support vectors), so it is also memory efficient.

Versatile: different Kernel functions can be specified for the decision function. Common kernels are provided, but it is also possible to specify custom kernels.

The disadvantages of support vector machines include:

If the number of features is much greater than the number of samples, avoid over-fitting in choosing Kernel functions and regularization term is crucial.

SVMs do not directly provide probability estimates, these are calculated using an expensive five-fold cross-validation (see Scores and probabilities, below).

The support vector machines in scikit-learn support both dense (numpy.ndarray and convertible to that by numpy.asarray) and sparse (any scipy.sparse) sample vectors as input. However, to use an SVM to make predictions for sparse data, it must have been fit on such data. For optimal performance, use C-ordered numpy.ndarray (dense) or scipy.sparse.csr_matrix (sparse) with dtype=float64.
"""

result = chain.invoke({'text':text,'topic':text})

print(result)

chain.get_graph().print_ascii()
