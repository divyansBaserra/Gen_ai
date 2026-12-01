# web se content uthkar langChain mein laod karsake ho --- webscrapting hi hue ek prakarse
# content bhai text hota h baki kuch ni
# it use 2 python lib i.e req[to go to url] and BeatifulSoup[to see html content and extract text from it]
# recomment to use more it static webpage with dynamic it struggle i.e js heavy pages so for that we need other lib i.e SeleniumURLLoader or etc

from langchain_community.document_loaders import  WebBaseLoader
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = ChatGoogleGenerativeAI(model = 'gemini-3.5-flash-lite')
parser = StrOutputParser()
prompt = PromptTemplate(
    template = 'Answer the following question \n {question} from the following text \n {text}',
    input_variables=['question','text']
)
url='https://www.amazon.in/Apple-MacBook-14-2-inch-powerful-platform/dp/B0HPGL1Z9H'
loader = WebBaseLoader(url)
doc = loader.load()

chain = prompt | model | parser
result = chain.invoke(({'question':'what is the product we are talking about?','text': doc[0].page_content}))
print(result)

# print(doc[0].page_content)
# print(doc[0].metadata)
# print(len(doc))

