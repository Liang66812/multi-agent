
import os
os.environ['CUDA_LAUNCH_BLOCKING'] = '0'
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3,4,5,6,7,8'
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


# 设置初始化采样参数
sampling_params = SamplingParams(temperature=0.1, top_p=0.95, max_tokens=1000)
QWEN2d5_7B_Math = "/mnt/data_B/lyf/Qwen2.5-72B-Instruct-AWQ" 
model_Math = AutoModelForCausalLM.from_pretrained(QWEN2d5_7B_Math, device_map="auto", trust_remote_code=True)
tokenizer_Math = AutoTokenizer.from_pretrained(QWEN2d5_7B_Math, device_map="auto")
def message_to_response_via_LLM(model, tokenizer, text, max_new_tokens=256):

    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    generated_ids = model.generate(model_inputs.input_ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.005)
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    return response


@app.post("/chat/")
async def chat(query: Query):
    query = query.text
    outputs = message_to_response_via_LLM(model_Math,tokenizer_Math, query)
    return {"result": outputs}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=50057)  #127.0.0.1    47.98.130.98 0.0.0.0


    

