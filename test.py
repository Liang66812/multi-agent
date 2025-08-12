#import torch
torch.distributed.init_process_group(backend='nccl')

# 获取本地进程的排名和世界大小
local_rank = torch.distributed.get_rank()
world_size = torch.distributed.get_world_size()

# 设置设备
device = torch.device(f"cuda:{local_rank}")

# 加载模型和分词器
model = LlamaForCausalLM.from_pretrained("/mnt/data_B/lyf/Qwen2.5-72B-Instruct", trust_remote_code=True)
tokenizer = LlamaTokenizer.from_pretrained("/mnt/data_B/lyf/Qwen2.5-72B-Instruct")

# 将模型移动到指定设备
model.to(device)

# 使用 VLLM 包装模型
vllm = LLM(model=model, max_model_len=4096)

# 这里可以添加你的推理或训练代码
# 示例：生成文本
input_text = "Hello, how are you?"
encoded_input = tokenizer(input_text, return_tensors='pt').to(device)
output = vllm.generate(encoded_input, max_length=50)
generated_text = tokenizer.decode(output[0], skip_special_tokens=True)
print(generated_text)

# 如果需要同步所有进程，可以使用以下代码
torch.distributed.barrier()