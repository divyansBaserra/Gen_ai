import os
os.environ['HF_HOME'] = 'D:/Huggingface_cache'

import torch
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    model_kwargs={
        "torch_dtype": torch.float16,
        "low_cpu_mem_usage": True,
    },
    pipeline_kwargs=dict(
        temperature=0.7,
        max_new_tokens=50,
        do_sample=True,
    ),
)

model = ChatHuggingFace(llm=llm)
result = model.invoke('what is the capital of india?')
print(result.content)
