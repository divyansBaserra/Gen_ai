from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()
model =  ChatGoogleGenerativeAI(model='gemini-2.5-flash')
# model =  ChatGoogleGenerativeAI(model='gemini-3.8-flash')
result = model.invoke('what is the capital of uttarakhand?')
print(result.text)