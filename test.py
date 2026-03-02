import requests
import json


#模型 ID	参数规模	类型	上下文
#gpt-oss-120b:free	117B 总参 / 5.1B 激活	MoE	128k
#gpt-oss-20b:free	21B 总参 / 3.6B 激活	MoE	128k
#deepseek-v3-base:free	67B	稠密	128k
#google/gemini-2.0-flash-exp:free	~8B	稠密	1M
#nvidia/nemotron-nano-9b-v2:free	9B	稠密	32k
#tencent/hunyuan-a13b-instruct:free	13B 激活	MoE	32k
#moonshotai/kimi-k2:free	~24B	稠密	128k
#qwen/qwen3-coder:free	7B–14B	稠密	32k–128k

# 配置信息（替换成你自己的）
OPENROUTER_API_KEY = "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"
# 直接指定具体模型（从之前的表格里选一个）
TARGET_MODEL = "gpt-oss-120b:free"  # 也可以换成 deepseek-v3-base:free / google/gemini-2.0-flash-exp:free 等

def call_openrouter_model(prompt, model=TARGET_MODEL):
    """
    调用 OpenRouter 指定模型，而非默认的 openrouter/free
    """
    # API 端点
    url = "https://router.openrouter.ai/api/v1/chat/completions"
    
    # 请求头（必须包含 API 密钥和模型指定）
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    
    # 请求体（核心：指定 model 字段为具体模型 ID）
    payload = {
        "model": model,  # 关键：这里不再是 openrouter/free，而是具体模型 ID
        "messages": [
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,  # 可调整：0-1，值越高回复越随机
        "max_tokens": 1024   # 最大回复长度
    }
    
    try:
        # 发送请求
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()  # 抛出 HTTP 错误
        
        # 解析响应
        result = response.json()
        return result["choices"][0]["message"]["content"]
    
    except Exception as e:
        print(f"调用失败：{str(e)}")
        return None

# 测试调用
if __name__ == "__main__":
    test_prompt = "解释一下 MoE 模型的激活参数和总参数的区别"
    response = call_openrouter_model(test_prompt)
    if response:
        print("模型回复：")
        print(response)