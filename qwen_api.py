
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '5,7'
import re
import json
import time
import random
import torch
import transformers
from datetime import datetime
import warnings
from vllm import LLM, SamplingParams
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer
warnings.filterwarnings('ignore') 
#from datasets import load_dataset


model_id = '/data/zhanganran/meta-llama/Meta-Llama-3-8B-Instruct'
model_id = '/data/zhanganran/models--meta-llama--Meta-Llama-3-8B-Instruct/snapshots/2b724926966c141d5a60b14e75a5ef5c0ab7a6f0'
QWEN2d5_7B_INST = "/mnt/data_B/lyf/Qwen2.5-7B-Instruct"
QWEN2d5_7B_Code = "/data/liangyunfei/google_download/Qwen2.5-Coder-7B-Instruct"
QWEN2d5_7B_Math = "/data/liangyunfei/google_download/Qwen2.5-Math-7B-Instruct"
QWEN2d5_72B_INST_AWQ = "/data/liangyunfei/Qwen2.5-72B-Instruct-AWQ"
#model_id = 'shenzhi-wang/Llama3-8B-Chinese-Chat'
#model_id = 'casperhansen/llama-3-70b-instruct-awq'
phi4_path = '/mnt/data_B/lyf/phi-4-gptq-int8'
# begin initializing HF items, need auth token for these
#hf_auth = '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'

#model_7B = AutoModelForCausalLM.from_pretrained(QWEN2d5_7B_INST, device_map="auto")
#tokenizer_7B = AutoTokenizer.from_pretrained(QWEN2d5_7B_INST, device_map="auto")

#model_phi4 = AutoModelForCausalLM.from_pretrained(QWEN2d5_7B_INST, device_map="auto")
#tokenizer_phi4 = AutoTokenizer.from_pretrained(QWEN2d5_7B_INST, device_map="auto")

#model_72B = AutoModelForCausalLM.from_pretrained(QWEN2d5_72B_INST_AWQ, device_map="auto")
#tokenizer_72B = AutoTokenizer.from_pretrained(QWEN2d5_72B_INST_AWQ, device_map="auto")
#model_Code = AutoModelForCausalLM.from_pretrained(QWEN2d5_7B_Code, device_map="auto")
#tokenizer_COde = AutoTokenizer.from_pretrained(QWEN2d5_7B_Code, device_map="auto")


from transformers import TextStreamer

#streamer = TextStreamer(tokenizer_7B, skip_prompt=True, skip_special_tokens=True)




import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn, json, datetime
app = FastAPI()

class Query(BaseModel):
    text: str


# 输入几个问题
prompts = [
    "你好，你是谁？",
    "法国的首都在哪里？",
]

# 设置初始化采样参数
sampling_params = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1000)
# 加载模型，确保路径正确
#llm = LLM(model="/mnt/data_B/lyf/Qwen2.5-72B-Instruct", trust_remote_code=True, max_model_len=4096, tensor_parallel_size=8)
vllm = LLM(model="/mnt/data_B/lyf/Qwen2.5-Math-7B-Instruct", trust_remote_code=True, max_model_len=4096, tensor_parallel_size=2)

@app.post("/chat/")
async def chat(query: Query):
    query = query.text
    outputs = vllm.generate(query, sampling_params)
    return {"result": outputs[0].outputs[0].text}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=50055)  #127.0.0.1    47.98.130.98 0.0.0.0


    

