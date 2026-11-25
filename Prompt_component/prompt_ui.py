import streamlit as st
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()
st.header('Research Tool')

paper_input = st.selectbox('Select Research Paper Name',['Attention is All You Need','BERT:Pre-Training of Deep Bidirectional Transformers','GPT-3: Language Models are Few-Shot Learners','Diffusion Models Beat GANs on Image Synthesis'])
paper_style = st.selectbox('Select Explanation Style',['Beginner-Friendly','Technical','Core-Oriented','Mathematical'])
length_paper = st.selectbox('Select Explanation Length',['Short(1-2 paragraphs)','Medium(3-4 paragraphs)','Long(detailed explanation)'])

# template
template = PromptTemplate(
    template="""
Please summarize the research paper titled "{paper_input}" with the following specifications:
Explanation Style: {paper_style}  
Explanation Length: {length_paper}  
1. Mathematical Details:  
   - Include relevant mathematical equations if present in the paper.  
   - Explain the mathematical concepts using simple, intuitive code snippets where applicable.  
2. Analogies:  
   - Use relatable analogies to simplify complex ideas.  
If certain information is not available in the paper, respond with: "Insufficient information available" instead of guessing.  
Ensure the summary is clear, accurate, and aligned with the provided style and length.
""",

input_variables = ['paper_input','paper_style','length_paper'],
validate_template=True

)

prompt = template.invoke({
    'paper_input': paper_input,
    'paper_style': paper_style,
    'length_paper':length_paper,
})

model = ChatGoogleGenerativeAI(model='gemini-2.5-flash')
if st.button('Summerize'):
    result = model.invoke(prompt)
    st.write(result.content)

